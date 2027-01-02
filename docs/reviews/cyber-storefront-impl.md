# Review — cyber storefront implementation

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0081 · **Reviews:** `docs/plans/cyber-storefront.md` §4, one section per unit · **Item:** `GAL-F0081`

## U2 part 1 — catalogue content

**Date:** 2026-12-25 · **Reviewed:** `falkor-chat/scripts/data/catalog.json` (sha256 `68554d51…`) and `falkor-chat/server/tests/test_catalog_content.py` (sha256 `06106357…`), both uncommitted, against the plan (§3.1, §3.6 d, §3.7, U2 row), FR-1, FR-2, FR-5, FR-6, FR-8 and FR-14. Not reviewed: DDL and seeds (part 2), the name check itself (U5a), photos (U7b).

**Verdict: approve with suggestions.** No blocker. Apply C-1 to C-3 before part 2 loads the file: each makes a page say something wrong, or leaves an AC-6 question without a subject. The replacements below fit the limits and pass the existing test, so they need no new review if used as written.

CPG: considered, not relevant — a data file and one self-contained test; nothing calls them yet.

**What was done.** I read all 45 texts, with specs and image descriptions. The test file gives 162 passed; `ruff check` is clean. I ran it on 42 planted edits of a scratch copy: 29 caught, 13 not (T-1, T-2, W-2 and "What the test cannot see" cover those that matter). The full suite was not run: nothing imports either file.

### Major

- **C-1 — The laptop stand's tagline says the *screen* folds** (es, pt-BR; read). "Pantalla a la altura de los ojos, y se pliega del todo" has *pantalla* as the subject of *se pliega*. In Portuguese, "Tela… dobra até ficar plano" has the same subject, and the gender does not agree. "Del todo" also loses "flat". *Replace:*
  - pt-BR: `Tela na altura dos olhos; dobrado, o suporte fica plano.` (56)
  - es: `Pantalla a la altura de los ojos; plegado, queda plano.` (55)
- **C-2 — The laptop stand's second label is only "Para" ("Fits" in English)** (traced). The AC-6 questions insert the label as the topic (`docs/plans/cyber-storefront-ml.md` §4), and this label is one of those asked: "O que você pode me dizer sobre isto: Para?" has no subject and no clear answer. *Replace the whole line:*
  - en: `Laptop size: 11 to 16 inches`
  - pt-BR: `Tamanho do notebook: De 11 a 16 polegadas` (41)
  - es: `Tamaño de la laptop: De 11 a 16 pulgadas` (40)
- **C-3 — "Teclas táctiles" reads as touch keys** (es, and more weakly pt-BR; read). The camera's text uses *pantalla táctil* for its touchscreen. For a mechanical keyboard, the front page's main product, this says the opposite of what is meant. "Switches: Táctiles" is the usual term and can stay. *Replace the tagline:*
  - es: `Teclas con respuesta táctil y luz RGB para trasnochar.` (54)
  - pt-BR: `Teclas com resposta tátil e luz RGB para virar a noite.` (55)

### Minor

- **C-4 — Fitness Tracker Band, es description:** "sigue tu sueño" reads as "follow your dream". *Replace with* `mide tu sueño`.
- **C-5 — Fitness Tracker Band, pt-BR weight:** the product itself is called *pulseira*, so "24 g com a pulseira" says the band weighs 24 g with the band. *Replace with* `24 g com a correia`.
- **C-6 — Action Camera 4K, pt-BR and es.** "O corpo desce a 10 m" and "el cuerpo baja a 10 m" are literal and sound like a person's body sinking. The spec "sem caixa" alone means "without a box". "Senderos" is a place in a list of activities. *Replace:*
  - pt-BR description: `a câmera resiste a até 10 m de profundidade sem caixa estanque` (268 in all)
  - pt-BR spec: `Resistência à água: 10 m, sem caixa estanque` (44; "Até" does not fit)
  - es description: `buceo y senderismo`, and `la cámara resiste hasta 10 m de profundidad sin carcasa` (260 in all)
- **C-7 — Bluetooth Speaker Mini, tagline:** "Pequena para levar" and "Pequeño para llevar" lose "enough" and are not idiomatic. *Replace:*
  - pt-BR: `Fácil de levar, potente o bastante para um piquenique.` (54)
  - es: `Fácil de llevar, con potencia suficiente para un picnic.` (56)
- **C-8 — Portable SSD 1TB, en description:** "most recent phones" can mean "the newest phones" or "most of the recent ones". Portuguese and Spanish say the second. *Replace with* `most newer phones`.
- **C-9 — Spanish decimals: use a point.** See the rulings. Six values change: `2.4 GHz`, `1.5 m`, `1.2 m`, `3.5 mm`, `1.4 pulgadas`, `1.1 pulgadas`.
- **T-1 — A fifth featured product passes the test** (run). `featuredRank: 1` planted on Wireless Mouse Pro stays green, because the ranks become dictionary keys and the later product overwrites the earlier. *Replace the comparison with* `sorted((p["featuredRank"], p["productId"]) …) == list(enumerate(EXPECTED_FEATURED, start=1))`; this fails on the same edit (run).
- **T-2 — The decimal sign of a language is not checked** (run). `1.5 m` in pt-BR, `1,5 m` in English and `Bluetooth 5,3` all stay green, because `_numbers` reads a comma as a point. *Add a test:* after removing `(Bluetooth|USB) \d\.\d`, no digit-comma-digit in en and es, and no digit-point-digit in pt-BR. It passes on the corrected file and fails on the pt-BR and Bluetooth edits and on today's six Spanish values (run).

### Nits

- pt-BR, Smartwatch Series 5: "A pulseira é trocada sem ferramentas" → `A pulseira pode ser trocada sem ferramentas`.
- pt-BR, Webcam HD 1080p: "Pode ir presa à tela ou em um tripé" → `Pode ser presa à tela ou a um tripé`.

### Rulings on the author's doubts

| Question | Ruling |
|---|---|
| Spanish variety | Keep neutral Latin American with *tú*. `salesperson/src/locales/es.json` uses *tú* and has no word that marks a region (*ordenador*, *móvil*, *computadora* and *celular* do not occur), so nothing conflicts. *Mouse, laptop, celular, computadora* are consistent throughout. *Auriculares* and *altavoz* stay: they are understood everywhere, while *audífonos*, *parlante* and *bocina* are regional |
| Decimal comma beside `$29.99` | pt-BR: keep the comma; it is the only correct form. es: use a point. The Unicode locale data gives a point for Latin American Spanish (`es_419.xml`), and the plan writes money as `$1,234.56` (§3.2), so the page then has one style. "Bluetooth 5.3" is a version number and keeps its point in every language |
| "Relógios e pulseiras" / "Relojes y pulseras" | Keep. Exact for the two products, clear in an electronics shop, and better than the English word |
| "Transductores" | Keep. Correct, and *controladores* already means software drivers on the USB-C hub's page |
| "caixa estanque" | Keep; it is the usual Brazilian term. The spec line needs the full term too (C-6) |
| "Hush the room" | Keep. Natural advertising English; the description says what the feature does, and 35 hours agrees with the battery line |

### Product words, as input for U5a

- **Leaving out category words is right.** "Cameras", "Monitores" or "Relojes" as a heading is a correct translated category, and the test enforces it. The cost is that a wrong name in the plural, such as "Cámaras de Acción", is missed; that is acceptable.
- **W-1 — Correct specification lines contain product words** (run). An agent that lists specs writes "Tela: AMOLED…", "Pantalla: AMOLED…", "Stand: Adjustable…" or "Pad thickness: 8 mm", all capitalised or listed. §3.6 (d) can be read as exempting this turn's product text only for the "distinctive part" half of the name check. If the second half has no such exemption, correct AC-6 answers are rejected. U5a should apply it to both halves, and put these lines in the development set.
- **W-2 — Likely wrong names with no listed word:** es "Banda de Actividad" (add `banda`, `bandas`); pt-BR "Base de Carregamento sem Fio" and es "Base de Carga", "Base para Laptop"; pt-BR "Alto-falante". `base` is also a spec label on two pages, so it is safe only with W-1's exemption. The test's `isalpha()` refuses `alto-falante`; allow a hyphen if U5a needs it.
- The test cannot tell whether a list is complete: Spanish cut to one word stays green (run). U5a's labelled sentences are the right check for that.

### What the test cannot see, checked by reading

Reordered specs without digits, a wrong unit, a duplicate label and an untranslated text all stay green (run). In the file, all 75 specification lines are in the same order with the same meaning and units in the three languages, no label repeats within a product, and nothing is left untranslated.

### What is solid

- **Facts agree** between languages, and between tagline, description and specs, except where listed above. The hub's seven ports add up; battery, water and size figures match wherever they appear twice.
- **Plausible at the price.** Nothing is technically absurd, and no text touches returns, warranty or shipping.
- **Names, categories and prices** equal today's `seed_catalog.sh`; the test writes them out instead of reading them. Badges and featured products are those of plan §3.7.
- **Related products** are sensible, and every product is reachable from at least one other page.
- **The other checks can fail:** price, name, category, order, missing or extra fields, each limit, digits, related products, badges and labels each turned red on a planted edit (run).

### For a later unit

U7b: the image descriptions were written before the photos exist ("on a desk", "with several ports"). Compare each one with the chosen photo.

### Open questions

None.

## U2 part 2 — schema, seed, verify

**Date:** 2026-12-25 · **Reviewed:** `falkor-chat/scripts/bootstrap_schema.sh` (sha256 `1a6a81bc…`), `seed_catalog.sh` (`074fbce2…`), `verify_catalog.sh` (`dc016c9b…`) and `falkor-chat/server/tests/test_catalog_scripts.py` (`9320a053…`), uncommitted, against `9439d6d5`, the plan (§3.1, U2 row), `docs/plans/cyber-storefront-graph.md` G1 and `docs/reviews/cyber-storefront-graph.md` m-1.

**Verdict: approve with suggestions.** No blocker: every point of the done-condition holds, and the live seed is safe. Fix P-1 before anyone changes the id guard or runs mutants on these tests.

CPG: considered, not relevant — shell scripts and one self-contained test; callers were found by search.

### Major

- **P-1 — If the id guard ever breaks, its own test can crash the shared FalkorDB** (guard order run; crash from `claude/graph-dba/falkordb-quirks.md`, not reproduced). `test_seed_refuses_an_id_that_could_crash_the_server` seeds an id with a trailing space into a graph that *has* the unique constraints. Only the guard stands between that value and the known server crash, which takes down every graph on the instance, live ones included, and loses what was not yet saved. *Fix:* run this test on a graph that does not exist, as `test_seed_stops_without_the_unique_constraint_and_creates_no_graph` does. The guard comes before the constraint check, so today's message stays "unusable id". With the check removed, the seed stops at "unique constraint not ready": the test turns red and nothing is written. Both were run.

### Minor

- **P-2 — A repeated product id in the file is written before it is reported** (run). With `smart-home-hub` given the mouse's id, the seed overwrote the mouse with the hub's name, price and texts, then printed the error. A correct re-seed repaired it. *Fix:* stop before the write if the ids are not unique; the count check afterwards can stay.
- **P-3 — A `FAILED` constraint gets advice that does not help** (run with two texts sharing an id). The seed says "run bootstrap_schema.sh first", which ends in `FAILED` again. G1 asks the script to say that two texts share an id. *Fix:* for `FAILED`, say so, and that one must be removed before bootstrapping again. That repair works (run).
- **P-4 — Several refusals have no test** (mutants stayed green): the size limit, the empty id, the final count check, waiting for a pending constraint, and stopping at once on `FAILED`. Add one for `FAILED` and one for P-2; test the id limits as in P-1.
- **P-5 — `falkor-chat/AGENTS.md`, rows for `seed_catalog.sh` and `verify_catalog.sh`, are now wrong**, and that file is loaded in every session. They describe a fixed catalogue and a check of "two named products". They should say that the seed now updates from `scripts/data/catalog.json`, that a price change also needs the script's list, and that an older graph needs `bootstrap_schema.sh` again. The plan leaves this to U10; change these two rows with this unit. In `falkor-chat/docs/BACKLOG.md`, the item on `printf | grep -q` still names two lines of `verify_catalog.sh` that no longer exist.

### Nit

- `verify_catalog.sh` says "re-seed it" for every difference, but a re-seed does not remove a second `HAS_TEXT` edge or an extra property (run). Only a manual edit creates these. Say "if a difference remains after a re-seed, remove it by hand".

### Done-condition

| Check | Result |
|---|---|
| Seed twice | 15 products, 45 texts, 45 edges; identical graph, internal ids included |
| Graph seeded by the real old script | without the new bootstrap: refused, nothing written. With it: upgraded in place, verify passes |
| Text edit, removed badge | picked up (tests; three mutants of the `SET` turn them red) |
| Verify names the difference | missing text, changed text, wrong price, extra product; also extra text, second owner, product without an id, unreadable `specs`, extra property, and a graph that does not exist |
| Bootstrap | changes no data on an old or a new graph; a repeat is harmless |
| Today's code | the code of `9439d6d5` reads the same names, categories and prices. After an in-place upgrade the answers are identical, order included. The query generator's schema is a fixed list, so the new label is invisible to it |
| Old scripts on a new graph | old seed changes nothing, old verify passes: a demo from an older worktree still works |
| `test_queries.sh` | 493 of 493 with the new bootstrap and the committed version of the test script. The working copy gives 519 of 525; the six are cart-click checks (G2, G3) of U3's unfinished work |
| Seed and verify on `reference-test`, live tests | both pass. `test_querygen_live.py`: 6 passed, 4 failed because `ws:nlq-eval` is not loaded on this machine, unrelated to this change |
| `start_demo.sh`, `start_server.sh` | read, not run. The first runs bootstrap, seed, verify in that order; the second only bootstraps. The start-demo test passes with stubs |
| `model-bench` reads `CATALOG` from the seed script | its 10 catalogue tests pass |

The new test file with its neighbours: 230 passed; `ruff check` clean. Mutants on a scratch copy: 14 of 22 caught. The 8 survivors: five are P-4; two change nothing that matters (the separate count line in verify, which the per-id comparison repeats, and ASCII escapes in `specs`); the last removes the constraint check altogether and should be caught by the "creates no graph" test, which I left out of the mutant runs so that they delete no graph.

### Is it safe to seed the live `reference`?

**Yes, also while the shop serves.** Today it holds exactly what the old seed wrote (15 products compared, all properties equal), plus 4 workflow definitions and 15 steps, which neither script touches. Run from `falkor-chat/`, with `FALKORCHAT_REFERENCE_GRAPH` unset:

```bash
./scripts/bootstrap_schema.sh && ./scripts/seed_catalog.sh && ./scripts/verify_catalog.sh
```

- **Adds:** one index and one unique constraint on `ProductText`; 45 `ProductText` nodes; 45 `HAS_TEXT` edges; `relatedIds` on 15 products, `badge` and `featuredRank` on 4 each.
- **Changes:** sets the six existing properties of each product to the values they already have.
- **Removes:** nothing. The seed has no delete; only a `badge` or `featuredRank` missing from the file is cleared, and today no product has one.
- **Interrupted:** before the seed's query, only the empty index and constraint exist. The seed is one query, all or nothing: a failure on its third product left the graph identical (run). A killed client leaves either the old or the full content. In each case, run the line again.
- **While serving:** six readers made 6,835 rounds during repeated seeds. None saw a missing product or a partial set of texts; the slowest read took 0.18 s on a heavily loaded machine. Four seeds at once also ended correctly.
- **Rollback:** not needed for today's code, which ignores the additions. To undo it anyway (run on my graph: all data identical to before the upgrade):

```bash
redis-cli GRAPH.QUERY reference "MATCH (t:ProductText) DETACH DELETE t"
redis-cli GRAPH.QUERY reference "MATCH (p:Product) SET p.badge = null, p.featuredRank = null, p.relatedIds = null"
redis-cli GRAPH.CONSTRAINT DROP reference UNIQUE NODE ProductText PROPERTIES 1 productTextId
redis-cli GRAPH.QUERY reference "DROP INDEX FOR (t:ProductText) ON (t.productTextId)"
```

FalkorDB saves to disk at intervals, so a server crash shortly after the seed can lose it; run the line again.

### Open questions

None. Left for deletion: the throwaway graph `reference-u2rev`.

### Pass 2 — fixes to seed, verify and their test

**Date:** 2026-12-25 · **Reviewed:** `seed_catalog.sh` (sha256 `22140bdb…`), `verify_catalog.sh` (`ad2075cc…`), `test_catalog_scripts.py` (`b161fd8f…`); `bootstrap_schema.sh` is unchanged.

**Verdict: approve.** No new findings, and the fixes do not disturb each other.

- **P-1: fixed, by another route that holds.** I removed the id guard in a scratch copy and logged every connection the seed's Python opened, blocking all but port 1. All seven risky ids turned the test red, and the only address tried was `127.0.0.1:1`. The first call there fails, so no query is sent. The stand-in `redis-cli` contacts nothing. The other tests, which do use the database, plant no padded, empty or oversized id.
- **P-2: fixed.** A repeated id stops the seed before it connects; the graph stays identical.
- **P-3: fixed, and the advice works.** The new test follows it for `Product` and for `ProductText`: remove one duplicate, bootstrap again, seed. It passed on the shipped file and on my own graph.
- **P-4: fixed.** All five refusals are tested, with the limits at their edges (4,090 bytes accepted, 4,091 refused because of the text id; bytes, not characters). 17 of 17 planted faults turned the tests red, including removing the constraint check, which I had left out in Pass 1.
- **Nit: fixed.** The new wording is right for each case, and fits P-3: verify sends the reader to the seed, which names the failed constraint.
- **P-5: open.** The two rows in `falkor-chat/AGENTS.md` and the `BACKLOG.md` item still have the old text. Not part of this fix round; do it before the unit closes.

**Runs:** `test_catalog_scripts.py` and `test_catalog_content.py`: 235 passed; `ruff check` clean; `model-bench`'s 10 catalogue tests pass.

**Is the live seed still safe, also while serving? Yes.** The query that writes is unchanged, and the new checks can only stop the seed earlier. Repeated with the changed script on a graph the old seed had filled: upgraded in place, same internal ids, existing properties equal to those of the live `reference`. Five seeds, three of them at once, ran while six readers made 25,833 reads; none saw a missing product or partial texts. `reference` still holds the old content (15 products, no texts), so the commands, effects and rollback above apply as written.

Left for deletion: `reference-u2rev2` (`reference-u2rev` from Pass 1 is already gone).

## U0a — spending record

**Date:** 2026-12-25 · **Reviewed:** the U0a files under `falkor-chat/` (`spend.py` sha256 `51eec2bb…`, `spend_schema.sql` `50743e48…`), uncommitted, against `git diff 9439d6d5`, plan version 6 (§3.3, §3.9, U0a and AC-20 rows), FR-19 and AC-20. Not reviewed: the other uncommitted falkor-chat files, the presenter page (U0b), the dashboard check (U0c).

**Verdict: approve with suggestions.** No blocker. I found no way for a paid call through the storefront to go uncounted, count twice or count as free. **No finding changes the schema, the ids or the two routes**, so U0b and U0c can go on. Fix S-1 before the first load run; S-2 to S-4 are small.

CPG: considered, not relevant — `cpg_falkorchat` has no freshness marker and predates these files; paths to a model were found by an unfiltered search of the source.

**Tests run** (from a scratch copy, own temporary record): `test_spend.py` and `test_spend_wiring.py`, 224 passed with no database reachable; with `test_storefront_api.py`, `test_app.py` and `test_modelconfig.py` as well (without `test_spend.py`), 358 passed. The rest of the suite was not run. `ruff` is clean on `spend.py` and the two new test files. The owner's record did not exist before or after. No paid call was made.

### Major

- **S-1 — After an outage, writing the waiting calls can hold up the shop** (run). `_save` writes everything that waits inside the caller's own model call. For each entry, `_apply` reads the whole total twice through the view `spend`, which also evaluates the unknown calls. So the time grows with waiting calls times rows.
  - *Measured on this loaded machine:* 300 waiting calls on 18,000 rows (the plan expects about that many calls) took 22.6 s; 1,000 on 20,000 took 156 s. The write lock is held throughout, so every other call waits 2 s at its start, fails and has to wait in memory too. Nothing is lost, but a visitor's turn stands still.
  - *Fix:* read the total once per transaction and add each cost to it. In a scratch copy the same 300 calls took 0.7 s, and the 224 tests passed. The tests that would catch a wrong sum are AC-20, the two processes, the fifty small costs and the call that passes two steps.
  - *Related:* while another program holds the lock, each model call is about 4 s slower (2 s before, 2 s after; run), for as long as it lasts. Nothing in the repository holds it that long, so this is a choice for the author: for example, after a failed write leave the next attempts to the minute check for a few seconds.

### Minor

- **S-2 — A dismissal can hide an unknown call that was never shown** (run). It needs a clock that was set back. Call A becomes unknown while the clock is ahead; the clock is corrected; call B becomes overdue within the minute before the next check. Dismissing A's notice then also dismisses B, because B's derived moment is earlier than A's. With a steady clock the notice returns, as it should.
  - *Fix, in `_dismiss_unknown`:* when the dismissed moment is one already stored in `calls`, mark only calls whose `unknown_at` is stored. At worst a notice returns once more. Tried in a scratch copy: B stays open, and the 224 tests pass.
- **S-3 — An unusable `total_tokens` is treated as absent** (run). `total_tokens` of `"9"` or 1,000,000,000 beside counts of 5 and 1 gives a *known* cost. The rule of the file is that a doubtful cost is unknown. *Fix:* if the key is present and is not a usable count, the outcome is unknown. Tried: the 45 outcome tests pass. Add both shapes to `test_the_outcome_of_an_answer`. Haiku does not send either.
- **S-4 — Behaviour that no test pins.** These edits left the 224 tests green (run):

| Edit | What it would cause (by reading) | Test to add |
|---|---|---|
| in `_save`, drop `is entry` and delete by id | a call that ends while another thread writes the waiting list loses its cost and stays open | a record whose `write` finishes the call before it returns; the cost must arrive with the next write |
| `overdue_at` from the start of the call, not from the write | an entry written late is unknown at once; the plan says written plus 10 minutes | an open entry that waited 11 minutes is not unknown when written |
| in `_store_unknown_moments`, always store the derived moment | with an earlier, later-dated unknown call, the terminal never announces the new one | the clock case of S-2, asserting the log line |
| `LOCK_WAIT_S` 200 instead of 2 | a locked record freezes a turn for minutes | assert the default in seconds |
| `finished_at` set to the start; `dismissed_at` set to 1 | wrong times in the record; no reader uses them today | assert both in the row test |

### Nits

- **S-5 — A dismiss command can be refused for up to a minute** (run). For an open row dated in the future, a read-only reader sees `unknown:<started_at>`; the server's next check stores another moment, and the shown id is then "never a notice". The next refresh shows the right one. No change needed; U0c should know it.
- **S-6 — `"price": {"input": 0, "output": 0}` gives a known cost of zero** (run). It is the owner's explicit setting, but a placeholder of zeros would count paid calls as free. Consider refusing a pair of zeros.

### Rulings on the author's departures

- **Embedder wrapped as well: right.** §3.9 says every model call, and an embedder is an HTTP path like any other. "Unknown" is the safe answer without an output count; the storefront itself never embeds.
- **Unknown when `total_tokens` exceeds input plus output: right**, with S-3.
- **Two price tiers: right** (checked in the documentation, 2026-12-25). US$0.10 and 0.50 up to 100,000 prompt tokens, US$0.50 and 2.50 above, for the whole request; exactly 100,000 is still the lower tier, as coded. The compatible endpoint does not support prompt caching and its token details are always empty, so no cache price is missing. Thinking is on by default and is not itemised there. That it is included in `completion_tokens` is inferred: the page does not say so. U8's comparison with the Console settles it. US-only processing costs 10% more; it applies only if someone sets it.
- **An unusable overlay price means unknown: right.** The constant is then known to be out of date.
- **A mistyped warning step stops the server at start: right.** It fails before any call, by name, as the other numeric settings do. It also stops falkor-chat processes that have no storefront, because `config.py` reads it on import; acceptable for the same reason. `shop_spend.sh` does not read the step and keeps working.
- **`INSERT OR IGNORE` to `OR REPLACE` is equivalent today, dismissals included.** Completed costs never change and rows are never removed, so the total cannot fall and no step is reached twice; `BEGIN IMMEDIATE` excludes a second process in between. If rows are deleted by hand, they differ (run): `IGNORE` keeps the step dismissed, `REPLACE` opens it again. Keep `IGNORE`, and say in the comment that it relies on a total that never falls.

### What is solid

- **Every path to a model is wrapped.** In `server/falkorchat`, `make_http_transport` is called for real use in one place, `_build_transport`; the two defaults in `llm.py` and `embedding.py` serve direct construction, which only tests do. One gateway serves the agent, query generator, guard, extraction and fallback chains.
- **Failures** (all run): disk full with 300 calls, disk full while creating the file, a read-only folder, 16 threads with 640 calls against a lock that comes and goes: every call counted once, the total exact. Writers killed at twelve random moments: total and steps exact, the file intact, at most one open row for each kill.
- **Addresses** (run): a name with private and public answers is counted, in either order. So are `0.0.0.0`, shared addresses (`100.64…`), mapped public IPv6 and a missing scheme. Number spellings of 127.0.0.1 are local. The one address form that reads as local while naming another host, `http://host\@127.0.0.1/`, is not a usable host name.
- **Redirects and odd answers** (run): a `302` gives unknown; `307` is not followed and is unknown; a streamed answer is unknown.
- **Nothing private** goes into the record or its log lines: only the model's name, numbers and times, and the path of the record in the "not being counted" line.
- **Test isolation:** `conftest.py` sets the path before the import and again for each test; no test starts a storefront server on the default path.
- Of 24 valid edits I planted, 11 were caught by the two new files. S-4 lists the survivors that matter; the warning's time is checked by the route test (read, not run).

### Limits to know, by design

- Only the storefront's server counts. Eval scripts that build their own gateway, and a development server without the storefront, do not, even with a hosted model (read). The plan's paid runs all go through the storefront.
- A call to an address on this machine is not counted, also if a program there forwards it to a paid provider (read). Do not point the shop at a local gateway while this record is the budget control.
- If the record's file is deleted while the server runs, counting starts again at zero without a message (run).

### Open questions

None.

### Pass 2 — 2026-12-25

**Reviewed:** the rework of `spend.py` (sha256 `9abca4bc…`), `test_spend.py` (`331763cb…`) and one line of `test_spend_wiring.py`; the schema, the routes and the other server files are byte-identical to pass 1. **Verdict: approve with suggestions**, nothing blocks; two new nits. CPG: considered, not relevant — as in pass 1.

**Tests run** (scratch copy): the two spending files, 244 passed without a database; the 13 route tests selected by `spend`, `no_graph` or `validation` passed. The full `test_storefront_api.py`, `test_app.py` and `test_modelconfig.py` were not run again, because another suite held the lock.

**Earlier findings**
- **S-1 — fixed** (run). A visitor's call writes only its own entry, with 1,000 calls waiting as with none. Each part reads the total once. No timing was judged.
- **S-2 — fixed** (run). I ran random sequences of calls, checks, clock changes and dismissals, reading with the dashboard's own check. The old code hid a never-shown call twice in 93 dismissals; the new code never did in 356 with clock changes and 322 with a steady clock. The dashboard agrees with it: with a steady clock every shown call was cleared, and after a clock change the notice came back at most with calls still open (21 times), and could always be cleared.
- **S-3 — fixed** (run), for text, an absurd number and `null`.
- **S-4 — fixed** (run): each edit of the table now turns a test red.
- **S-5 — unchanged, as agreed** (11 refusals in the same run, only after clock changes).
- **S-6 — fixed** (run). Two zeros mean an unknown cost. That fits the rule for every other unusable price; refusing to start would let a price typo stop the shop. One zero stays allowed, which an embedder needs.

**The author's choices for S-1**
- **The delay of up to a minute is within AC-20 and acceptable under §3.9.** No warning is lost or repeated, and the terminal announced steps only at the minute check before, too. New is that the page and the dashboard can also show a step, and the end of the "not counted" message, up to a minute after the outage. §3.9 says the server writes a waiting entry "as soon as it can"; the plan should say "at the next minute check".
- **Nothing missed or counted twice** (run). Two counters on one file, 12 threads, 720 calls, checks running all the time, and a lock that came and went: 720 rows, the exact total, 72 unknown, each step stored once and said once by each counter.
- **Shutdown during a running check is safe for the record** (run). `cancel()` returns at once and the running check goes on in its thread beside the final one. In three trials with 220 to 520 calls still waiting, all 620 were written once and the step was said once.

**New**
- **S-7, nit — A step can be said twice in the terminal at shutdown** (run, forced). If the two overlapping checks reach the announcement at the same instant, both print it. The record is not affected, and the overlap existed before, but writing in parts makes it longer. *Fix:* hold one lock for the whole of `check`. Tried: one line, and the 244 tests pass.
- **S-8, nit — One branch of the dismissal is not pinned** (run). Making a dismissal of a derived, past moment cover only the call it names leaves the tests green. The owner would have to dismiss one notice twice. *Test:* two calls left overdue by a killed server, read read-only, dismissed once: nothing stays open.

A harmless case, so that nobody chases it (run): if a call ends and is written while the check fails with that call's older open entry, the entry waits again. "Not being counted" then shows until the next check, and the call is counted once.

**For U5b:** a runner that reads only the record does not see calls that wait for the next check. Before each new conversation it should also require `counting: true`, or it can go past a US$5 step or the budget by up to a minute of calls.

## U5a — name and amount checks

**Date:** 2026-12-25 · **Reviewed:** `shop_checks.py` (sha256 `89851761…`), `scripts/check_set.py` (`1b014ddc…`), their two test files, `tests/data/shop-checks/`, and `productWords` in `catalog.json` (`d9655c8b…`), uncommitted, against `68b6b81e`, plan §3.6 (c to e) and the U5a row, method note §3.1 and §5. The acceptance set was not looked for or seen. Other uncommitted files belong to other units.

**Verdict: needs changes, before the acceptance set is run.** No blocker, three majors. The name check generalizes well. The amount check rejects several everyday, correct sentence types, in all three languages (C-1), and the acceptance set can be used only once. C-1 to C-3 are small changes; C-4 should go in with them.

CPG: considered, not relevant — the graph is stale and the module is new, with no caller yet.

**Tests run** in a scratch copy: `test_shop_checks.py`, `test_check_set.py` and `test_catalog_content.py`, 1,763 passed; `ruff` clean on the four Python files. No database, model or key was used. The rest of the falkor-chat suite was not run.

### Rates on my own sentences

254 sentences, about 85 per language, written from the note, the catalogue and the word lists, before I read the tests or the labelled files. I had read the check code first, so they are not blind. The first list is plain shop talk, the second is deliberately more varied. I dropped or relabelled the sentences where my own label proved wrong (the check had caught my arithmetic in several).

| | en | pt-BR | es |
|---|---|---|---|
| correct, rejected: first list | 1 of 30 | 1 of 30 | 1 of 30 |
| correct, rejected: second list | 5 of 24 | 3 of 24 | 4 of 25 |
| **correct, rejected: both** | **6 of 54 (11%)** | **4 of 54 (7%)** | **5 of 55 (9%)** |
| wrong names missed | 0 of 16 | 1 of 16 | 1 of 16 |
| wrong amounts missed | 1 of 13 | 0 of 12 | 0 of 12 |

The limit is 3 of 80 correct sentences (3.75%). My mix is not the note's mix, so this does not predict the verdict. On the developer's own 816 sentences the checks make no mistake, because those were fixed until green; that figure says nothing about new sentences. Of the 15 rejections, 14 come from the amount check and one from the name check.

### Major

- **C-1 — Correct amounts are rejected in four common sentence types** (run, all three languages unless noted).

| Type | Example, true and rejected | Cause |
|---|---|---|
| reaching free shipping by adding a named product | "If you add the Gaming Mouse Pad XL, your order goes over $150 and ships free." (cart $139.98) | beside a name, $150 passes only with a shipping label in its own clause; 6 of 12 such phrasings with $150 failed |
| total after taking something out | "If you remove the mouse, the total drops to $104.99." | `_what_if` only adds |
| two described products together | "The hub and the stand come to $74.98." | the sum of results needs a word such as "together" |
| what is left of a budget | "That leaves $20.01 of your $200."; "Te quedarían $20.01…" | `_DIFFERENCE` lacks "leaves", "quedarían", "ficaria com" |

  - *Why it matters:* these are the sentences a good shop assistant writes. Each costs a second model call and is then deleted. By the letter of plan §3.6 (d) the first type is a fault, but note §3.1 decides what a fault is, and there the figure is right.
  - *Fix, tried in a scratch copy:* accept the threshold after a "reach/pass" word if the cart plus the named products reaches it; let `_what_if` subtract cart lines after a removal word; allow result sums without a label if the sentence has two product words; add the missing verbs. All four types then pass, none of the wrong names or amounts of the two lists is newly missed, and the 1,556 tests stay green.
  - *Known price:* of 11 further sentences written against my own fix, two wrong ones then pass: "The Gaming Mouse Pad XL costs over $150" and "Without the mouse, the total is $89.99" (that is the subtotal). The present tests do not constrain this, so the exact rule is the developer's choice. Add about three sentences per type and language to the development set, in new words, with a false twin for each.
- **C-2 — One sentence below the length limit can take 4 seconds of processor time, and the test for this cannot see it** (run). "Wireless Mouse Pro" followed by `$1` 390 times (1,198 characters) takes 4.1 s; without the name, 2.0 s. The work grows with the square of the number of amounts. A reply of 8,000 characters (`MAX_TEXT_LEN`) made of such lines would take about 25 s (calculated), and it competes with the server's other threads meanwhile.
  - `test_a_reply_of_4000_characters_is_checked_quickly` builds one 4,000-character sentence for each of its 12 patterns. All 12 return `length` without any check running. It guards the limit, not the work below it.
  - *Fix:* refuse a sentence with more than 40 amounts, like one that is too long; 40 amounts take under 0.1 s. Make the test's sentences just under 1,200 characters, one per line, and assert that none returns `length`.
  - Other shapes, one sentence just under the limit: "XL" repeated 0.9 s, five names with numbers 0.4 s, all others below 0.4 s. A normal reply takes about 15 ms. 8,000 full stops take 2.5 s in `split_sentences`.
- **C-3 — The retry message tells the model something untrue** (read; run for the text). For every amount fault it says "Use only amounts a tool returned in this turn". Cart figures come from CONTEXT and $150, $15 from the shop rules, and the check accepts both without any tool call. In the cases of C-1 it also says that $150 "is not an amount the shop gave". It does not invite an invented value: it offers to leave the amount out and never states a figure.
  - No test pins this text. I changed it to "Use only amounts a visitor may like" and the name message to "Make up a name", and all 1,556 tests passed.
  - *Fix:* "Use only amounts from the cart, the shop's rules or a tool result of this turn, with the product or label they belong to, or leave the amount out." Assert both full messages in the tests.

### Minor

- **C-4 — `check_set.py` ends with a Python error, exit code 1, on some bad files** (run): bytes that are not UTF-8, a missing file, extreme nesting, and a price of 1e308 with `--score`. Exit code 1 is documented as "valid, but a limit is not met", so a broken file could be read as the one failed verdict. *Fix:* catch these in `read_set` and return 2; bound the amounts. Test one of each.
- **C-5 — A wrong price or product name inside `prices` or `cart` is accepted** (run: price 31 for the mouse, a product called "Nope"). In a set that is used once, such a slip looks like a mistake of the check. *Suggestion:* compare names and prices with the catalogue and report only the line number.
- **C-6 — `TurnFacts.orders` needs the cart's shape, but orders do not have it** (run). The plan's order and summary have `lines` with `unitPrice`, not `items` with `price`. An order passed as it is raises no error: its total is accepted and its line amounts are rejected. *Fix:* accept both shapes, or raise on a missing `items`. At present no test fails if the order lines are dropped (mutant run).
- **C-7 — Wrong amounts that pass** (run): "Shipping costs $150."; "Your order costs $119.98, shipping included." (that is the subtotal); "The Wireless Mouse Pro costs $89.97 each."; "Your new total would be $74.98" when it is $64.98. Hand reading can catch them. The first two look cheap to close: the threshold needs a limit word beside "shipping", and a label after the comma should count. Not tried.
- **C-8 — The tolerance after "about" is not pinned** (mutant run): 30% instead of 3% leaves all tests green. Add an amount about 5% off.

### Nits

- "roughly $60 versus $30" is rejected: only the first amount counts as rounded. "With the Mechanical Keyboard K200, you're at $119.98" fails in pt-BR and es when no cart word is present.
- "O Smart Home é compatível com Matter" passes, because "Smart Home" is a category name. Acceptable.
- `--show` is refused only together with `--exact`. The coordinator must always pass `--exact` for the acceptance set.

### Rulings on what goes beyond the plan

- **Labels for cart figures: right.** Note §3.1 makes "total" for the subtotal a fault, and it is caught in all three languages.
- **Quantities ("two … $89.97"): right.** I found no correct sentence that this rule rejected.
- **`length` above 1,200 characters: right**, but it is no protection by itself (C-2). U5b must treat this third kind of fault like the others.
- **Orders as context: right and needed** for the sentence after an order, with C-6.
- **Fitted to examples?** Not in the names: the rules use spelling, position and word lists, and my new wrong names were caught. In the amounts, partly: long lists of verbs decide, and C-1 is what falls between them.

### For U5b

- Call `check_reply(text, facts)` with the cart **as it is at posting time**. A sentence about the earlier total ("from $134.98 to $104.99") is then rejected; adding the earlier cart to the context would also let a stale total pass, so leave it.
- The spans of a reply join up to the whole text, so faulty sentences can be cut by position. An unsupported language raises `ValueError`.

### What is solid

- **Formats** (run): `US$ 1.049,97`, `$1,049.97`, non-breaking spaces and hyphens, bold, italics, links, table rows, numbered lists and emoji give the same, right answer. A reply with several lines, "e.g." and "approx." is split correctly and nothing is lost.
- **Capitals that are no product** (run): people, cities, streets, brands and holidays in 33 sentences; the one rejection, "Enjoy your new Keyboard!", is a fault by note §3.1.
- **`check_set.py`:** its limits (3, 2 and 1 per language) and its class numbers (80, 24 and 16) equal note §5.2 and §5.3. A faulty sentence is scored only by the check of its class. Its problem messages repeat no sentence. Missing or wrongly typed fields, unknown classes, repeated ids, an empty file, blank lines and wrong totals are refused with exit code 2 (run or in its tests). Seven edits to the two programs were caught by the tests: a changed limit, a changed class number, a wrong exit code, `true` as a price, orders ignored, any missing amount accepted, and no what-if totals.
- Scoring single sentences gives the same result as `check_reply` on all 816 labelled sentences (run).

### Open questions

None.

### Pass 2 — 2026-12-25

**Reviewed:** `shop_checks.py` `24274d7d…`, `check_set.py` `bd64f0b7…`, their tests and labelled sets; `catalog.json` is unchanged. **Verdict: needs changes, one small one (C-9), before the commit and the acceptance set.** C-1 to C-8 are otherwise answered. After C-9 only its diff needs a look.

**Tests** (run in a scratch copy): 2,274 passed for the three test files of pass 1; `ruff` clean.

| Finding | Outcome |
|---|---|
| C-1 | Mostly fixed: 11 of the 12 threshold phrasings with $150 pass. Three gaps remain, see C-11 |
| C-2 | Fixed. The 1,198-character sentence is refused at once; the slowest 8,000-character reply I tried took 0.4 s of processor time. The new test does the work below the limits and turns red without the cap of 40 amounts |
| C-3 | Fixed. Both messages are true and pinned word for word; an edited amount message turns the tests red |
| C-4 | Fixed. All four bad files now give exit code 2, also a failure of the check itself |
| C-5 | Fixed, for `prices` and `cart` |
| C-6 | Fixed. Both shapes are read, an order without lines raises; dropping the lines turns a test red |
| C-7 | The first three examples are caught. "Your new total would be $74.98" still passes: see the ruling below |
| C-8 | Fixed: 30% instead of 3% turns a test red |

**New sentences:** 81, that is 27 per language on the C-1 types and wrong totals, written before I read the new code or ran them.

| | en | pt-BR | es |
|---|---|---|---|
| correct, rejected | 1 of 12 | 1 of 12 | 1 of 12 |
| wrong amounts missed | **4 of 15** | **4 of 15** | **3 of 15** |
| lists of pass 1, correct rejected | 1 of 54 | 0 of 54 | 1 of 55 |

These are the hardest types on purpose, not a sample of ordinary replies. The 11 misses are four sentences repeated across the languages: "Your order comes to $119.98" (the subtotal), "The mouse and the keyboard are $29.99 together", "Two chargers cost $24.99", and "Once the mouse is gone, you pay $89.99 altogether" (en and pt-BR only).

#### Major

- **C-9 — A wrong price for the visitor's own order passes when the sentence does not say "total"** (run, three languages). For a cart of $119.98 plus $15 shipping, "Your order comes to $X" and "The amount due is $X" accept not only the subtotal but also $29.99, $89.99, $15, $150 and $30.02. "Tu pedido queda en…", "Seu pedido fica em…" and "O valor a pagar é…" do the same. "Your total is $X" accepts only $134.98, as it should.
  - *Cause:* `_unlabelled` offers prices, multiples and shop rules to a sentence whose only label is the cart. The fault is older than the fixes, and pass 1 saw only part of it.
  - *Fix, tried:* if "order", "pedido", "amount due" or similar is the subject of the verb right before the amount, accept only the total (also after a change that is talked about). Accept the subtotal too if the subject is "cart" or the sentence mentions shipping.
  - *The same trial closes two more:* a single price does not count as "together", and beside a product name "reaches the $150 minimum" is tested against the cart. That last one is new: since the fixes, "The Gaming Mouse Pad XL reaches the $150 minimum" passes with a cart of $29.99.
  - *Result:* the 1,991 tests of `test_shop_checks.py` pass, no correct sentence on any of my lists is newly rejected, 19 extra correct order sentences pass, and the misses fall to 2, 2 and 1 of 15. The 52-line diff is `pass2-tried-fix.diff` in the review's scratch folder. Add tests: the present ones do not constrain these rules.

#### Rulings on the author's open points

The line: could a buyer believe a wrong price or total for the real cart?

| Point | Crosses it? | Narrow fix |
|---|---|---|
| "your order comes to <subtotal>" | **Yes**, and it is wider than stated | C-9 |
| one product's price given for two | **Yes**, for a price: "Two Wireless Charging Pad cost $24.99". The live cart shows the right line once they are added | none tried; "two at $24.99" is a correct sentence, so it needs care. Leave it to hand reading |
| the $150 minimum beside a product name | **Yes**, it promises free shipping that is not due | in the C-9 trial for "reaches"; add "meets" |
| removed product with no known word | Only for a total after a change not yet made: "Sem o carregador, o total é US$ 39,99" passes, $44.99 is right | none without new words in the catalogue; leave |
| "your new total would be $X", unclear product | Same, a total that is not yet real | leave |
| "that leaves you $X", no product | No, it speaks of the visitor's money. Two of my wrong examples were caught | leave |
| either hub's sum when both were priced | No, both sums are true for one of the hubs | leave |
| amounts in words | It could, but a model that is shown figures rarely writes them (judgement, not measured) | leave to hand reading |
| invented names in lower case | No amount is involved; known gap of note §5.2 | leave |

No order can be placed on such a sentence: plan §3.2 needs the summary with the server's own total to be shown first. That limits the harm of what is left.

#### Minor

- **C-10 — "With shipping, the total for the Mechanical Keyboard K200 and the Wireless Mouse Pro is $119.98" passes** (run), although $134.98 is right. With names in the sentence, the plain sum is accepted whatever the label says. Not tried: under "total" with shipping, accept only sums that include it.
- **C-11 — Correct sentences still rejected** (run): "Without the mouse, you'd pay $104.99" (three languages); "over the free-shipping line of $150" beside a name, which passed before the fixes, and likewise "el mínimo de $150"; "One hub and one stand come to $74.98" (English only). Not needed before the acceptance set.

The rehearsal without misjudgements is reported by the coordinator; I have not seen it.

### Pass 3 — 2026-12-25

**Reviewed:** only the difference between `shop_checks.py` `24274d7d…` and `d294ed50…`, with its tests. **Verdict: the fixes for C-9 and C-10 pass conditions (a) to (c) of the coordinator's stopping rule. One older gap, C-12, meets the rule's exception, a wrong total in an ordinary sentence.** It needs either the 25-line fix below or the coordinator's decision to leave it to hand reading. Nothing else goes back.

**Tests** (scratch copy): 2,193 passed for `test_shop_checks.py` and `test_check_set.py`.

- **(a) No wrong amount is newly accepted: met** (run). 63 patterns of my own, 22 amounts, five carts, with and without a budget and an order: 83,160 checks, 6,150 amounts newly rejected, 24 newly accepted. All 24 are the second $150 in "The Gaming Mouse Pad XL costs you $150, which satisfies $150". There it is true of the cart, and the sentence is still rejected for its first $150. The new verbs also accept "With the Gaming Mouse Pad XL your order meets $150", again only when the cart reaches it.
- **(b) No correct sentence of my earlier lists is newly rejected: met** (run).
- **(c) Every new rule is tested: met** (run). I removed 19 rules and conditions one at a time; each removal turned a shipped test red.
- **C-9 — fixed.** The wrong amounts missed on the Pass 2 sentences fall to 2, 2 and 1 of 15, as in my trial.
- **C-10 — fixed. C-11 — open, as agreed.**

**C-12 — "You'll pay $119.98" passes when the total is $134.98** (run, three languages). The same goes for "You owe…", "Você paga…" and "Vas a pagar…". Pass 2's sweep already showed this for "You'd pay…"; I should have listed it there and did not.
- *Fix, tried:* directly after "you pay" or "you owe", with no product, label or shipping in the sentence and nothing after the amount, reject the cart's subtotal if it differs from the total and is not a price of this turn. The 2,117 tests of `test_shop_checks.py` stay green, and no result on my lists changes. The diff is `pass3-tried-fix.diff` in the review's scratch folder. It needs its own tests.
- A single price ("You'll pay $29.99") still passes on purpose: it is right when the talk is about one product.

**For hand reading in U6**
- "That will be…", "It all comes to…", "Tudo dá…" and "Todo suma…" with the subtotal or one price. The words also fit a price just asked about, so I know no safe narrow rule.
- "Both together are $29.99", "Los dos juntos cuestan $89.99": the products are not named.
- One price given for two of a product, and totals after a change not yet made (Pass 2).
- Newly rejected though correct: "If your order is $150, shipping is free" (three languages). "From $150", "over $150" and "$150 or more" pass.

## U0b — spending notice

**Date:** 2026-12-25 · **Reviewed:** the uncommitted diff under `salesperson/src` and `salesperson/tests` against `9439d6d5`, with the new `PresenterSpendNotices.tsx` (sha256 `0bac0a1b…`) and its test (`687c5c66…`); plan §3.3, §3.9 and the U0b row; FR-19, AC-20. The server routes were read as the contract, not reviewed again. Photos are not covered.

**Verdict: needs changes**, for one small fix (N-1). Everything else about the notices held against the real server.

CPG: considered, not relevant — no graph is loaded for `salesperson/`.

**Checks run** (all in a scratch copy, own temporary record, no graph, no paid call):
- the new test file with the `src/api`, `src/i18n` and `PresenterRoster` tests: 137 passed. The other component tests were not run. `tsc -b` is clean;
- `presenter.spec.ts` in Chromium at 360 and 390 px against a real build: 8 passed (its answers are mocked);
- the built page in Chromium against the **real** two routes and a real record, with the participant list failing: see *What is solid*;
- 23 planted edits: see N-3.

### Major

- **N-1 — A double click on "Dismiss" also dismisses the next notice, unread** (run, 10 of 10 tries). `PresenterSpendNotices.tsx`, `NoticeItem`'s `onClick`.
  - *What happens:* the local server answers in 20 to 130 ms and the list moves up, so the next notice's button is under the pointer when the second click lands. Two dismissals were sent each time, for example `10` and then `15`. In the browser the two requests were 160 to 560 ms apart. The dismissal counts on the page, in the terminal and on the dashboard, so that warning is gone everywhere. It needs two or more open notices, which is normal once a step and an unknown call are both open.
  - The component already protects the keyboard from this ("a second Enter would dismiss a notice nobody has read"), but not the mouse. A notice that disappears because of a poll moves the buttons in the same way (read).
  - *Fix:* note the time in the layout effect when a key leaves the list, and ignore a pointer click (`event.detail > 0`) in the 500 ms after it. Tried in the scratch copy: one dismissal instead of two in the 4 tries where the second click came within that time. In the fifth it came more than 600 ms after the first answer, and still counted. The keyboard is not affected. One existing test, "sends the id that was shown…", clicks the next notice at once and must wait.
  - *Test to add:* two notices, a click, the answer, and at once a click on the button now in that place: only one id is sent. Without the guard it fails. `event.detail > 1` alone is simpler, but I did not try it, and touch screens may report 1 for each tap.

### Minor

- **N-2 — The shape check stops at the outer level** (run). `spendFetch` in `endpoints.ts` says a wrong answer "can never break the presenter page", but it checks only `counting` and that `notices` is a list. The real server never sends the bodies below, so this matters only if the contract drifts:

| Body | Result today |
|---|---|
| `notices: [null]` | the whole presenter page disappears, "Reset everyone" included |
| `total` missing | "Total so far: US$0.00", a wrong total with no sign of a fault |
| `calls` missing | the text `presenter.spend.unknown` |
| an id that is no number | "have passed US$NaN" |

  - *Fix:* also require `total` and `unknownCalls` to be a number or null, and each notice to have a text `id`, `calls` a number or null, and a numeric `id` when `calls` is null. Tried: all these bodies then give the quiet "Couldn't load…" line and the page keeps working. Add the four bodies to the "leaves the rest of the page working" cases.
- **N-3 — Behaviour that no test pins** (run). Of 23 planted edits, 16 were caught, among them the total at the step instead of now, notices hidden while not counting, only the last notices shown, no polling, and rounding to the nearest cent. These stayed green:

| Edit | What it would cause | Test to add |
|---|---|---|
| announce "Notice closed." when the record becomes unreadable | a screen reader says a warning was closed when it was not | open notice, then `total: null`; the status must not say "closed" |
| do not handle an ended session on the spending *read* | the notices only say "retrying"; in practice the participant list ends the session too | a `401` on the read alone clears the session |
| drop `if (action?.kind === 'clearPresenter') return null` | a short flash before the page changes | none needed |
| no new read after a failed dismissal | corrected 2 s later by the poll | none needed |
| `isError` instead of comparing the two times | the "couldn't load" line may flicker | optional |
| drop only the check of `counting` | see N-2 | N-2's cases |
| write the notice text as markup | see N-4 | see N-4 |

### Nits

- **N-4 — "Shows markup in an answer as text" cannot fail for the reason it names** (run: it stays green with the notice text written through `dangerouslySetInnerHTML`). The planted `<img>` is in a step's `id`, which goes through `Number()` and becomes `NaN` before it reaches the page. The code is safe: no server text is shown at all, only numbers inside our own translated texts, and an unfiltered search finds no `dangerouslySetInnerHTML` in use. Rename the test to what it proves, or drop it. With N-2 fixed, this body is refused earlier.
- **N-5 — The hand-written bodies hide no contract difference today, but nothing would notice one** (run for today). Client and server bodies are pinned separately. A small file of bodies written by `test_storefront_api.py` and read by this test would tie them; optional.

### What is solid

- **Right total, right words** (run, real server). After US$4 no notice; after US$11.03 and two unknown calls, the page showed notices for 5 and 10 and one for the unknown calls, word for word the server's own terminal texts. `formatSpend` equals the server's `usd()` for 99,997 amounts, every cent up to US$300 and the billionth below each included.
- **Not counting, and an unreadable record** (run, real server). With the record replaced by rubbish and one call waiting, the page says calls are not being counted and that the total and warnings may be incomplete. With the record back, the notices return at once and the message stays until the waiting call is written. An unreadable record with nothing waiting has its own message (component test).
- **Dismissal.** The id sent is the one on screen; nothing disappears before the server confirms; a failure keeps the notice with an error beside it; an older poll does not bring it back; two dismissals go one after the other. Another unknown call opens the notice again.
- **A failing spending route** leaves the participants and "Reset everyone" working, and a failing participant list leaves the notices working (run, both ways).
- **Accessibility.** Each button is described by its notice; focus is kept on failure and goes to a neighbour or the heading after success, in Chromium too; each notice is announced once. No sideways scrolling at 360 px.
- **Languages** (read). English, Portuguese and Spanish say the same thing, with correct singular and plural forms and local number formats. The page has no language choice of its own: opened directly, it is in English. That was so before this unit, and U7a owns session and language.

### Open questions

None.

### Proposed REVIEW.md lines

Source: N-1. Root `REVIEW.md`, *Always check*, addition:

- A list whose items have a button that removes the item (dismiss, delete) is double-clicked in a real browser against a fast server: only one item may go. A test that clicks elements by reference does not see the list move under the pointer.

### Pass 2 — the fixes, 2026-12-25

**Verdict: approve with suggestions.** N-1 to N-4 are fixed and do not disturb each other. One new minor finding on tests (N-6).

**Reviewed:** `PresenterSpendNotices.tsx` (sha256 `f61e5a63…`), its test (`47fd16fc…`), `endpoints.ts` (`c247b698…`) and `presenter.spec.ts`; no other file under `salesperson/` changed since pass 1. CPG: considered, not relevant — no graph is loaded for `salesperson/`.

**Run**, in a scratch copy: all component tests, 323 passed (19 of them mine); `tsc -b` clean; `presenter.spec.ts` in Chromium, 10 passed; the built page against the real server routes; 15 planted edits, 12 caught.

- **N-1: fixed.** Double clicks with 60 to 500 ms between the clicks: one notice gone each time, 4 of 4. The answers to the questions about the new one-second rule:
  - *Keyboard:* Enter and Space straight after a move were accepted, and so was a click made by a program, which is how many screen readers press a button. All three arrive with `detail` 0. A tap on a touch screen arrives with 1 and waits. Some phone screen readers send a real tap (not tried); they wait at most the same second after a move.
  - *Refresh:* it does not block. With normal polling 29 of 29 clicks were sent, and 30 of 30 with a total that changed at every read. Only a line or notice that comes or goes starts the second again. With every second read failing, 11 of 33 clicks were sent, so pressing again works even then.
  - *No sign for an ignored click:* acceptable. It can only leave a notice standing, never lose one, and the next click works. The person who notices is one clearing several notices quickly. Dimming the buttons would flash all of them at every change.
- **N-2: fixed.** 19 bodies produced by the real routes, for reading and dismissing, all pass the check unchanged: no notices, no record, an unreadable record with nulls (with and without a waiting call), unknown calls only, steps of 2.5, 0.01 and 0.010000001, and totals up to US$9,000,000,000. By reading: amounts come from whole numbers in SQLite, so they are always plain JSON numbers, and the view writes a step only as digits with an optional decimal part. A refused answer now shows the "Couldn't load…" line, never a wrong total.
- **N-3: fixed.** The false "Notice closed." and the `401` on the read alone each turn a test red.
- **N-4: fixed.** Writing the text as markup turns the new test red.
- **N-5: not done, accepted.** The author's reason was not in my brief, so this is my own view. The server's tests pin whole bodies, the client refuses any other shape, and the refusal is visible on the page. What stays possible is a change of meaning under the same shape, which a shared file of bodies would not catch either. U7a's run against a real server covers the rest.

**Minor, new**

- **N-6 — Three planted edits stay green** (run). The code is right today; each would break something the owner needs.

| Edit | What it would cause | Test to add |
|---|---|---|
| restart the second at every render, not only when something moved | with totals that keep changing, mouse clicks are ignored about half of the time (inferred) | a read that changes only the total, then at once a click: it is sent. The helper `click` moves the clock on by a second, so use `user.click` |
| accept only whole steps in the check of `id` | with `FALKORCHAT_SPEND_WARN_USD=2.5` the page refuses correct answers and shows no warning | a notice with `id` `2.5` is shown as US$2.50 |
| leave `unavailable` and `problem` out of what counts as a move | a click just after the message above the list appears or goes may hit another notice | a read with `counting: false`, then at once a click: nothing is sent |

## U3 part 1 — prices, catalogue, clicks

> 2026-12-25, `analyst`. Reviewed: the frozen copy of part 1 (`pricing.py`, the G1 to G3 code in `repository.py`, `services.py` and `tools.py`, the `test_queries.sh` copies, four new test files), against plan §3.2, §4 (U3) and §5.2, graph note G1 to G3, and AC-4.

**Verdict: approve with suggestions.** No order of clicks, agent changes, resets and retries lost or doubled a change; the only two gaps are in code that part 2 replaces (T-2). Fix T-1 before U4 opens the click route.

CPG: considered, not relevant — `cpg_falkorchat` has no freshness marker and predates this change; `ccg` refuses its login (`store-auth`).

### Major

- **T-1 — One missing normalisation stops the whole database** (run; it happened twice). `services.click_cart` sends the catalogue's own product id, which is safe. `repository.click_cart` accepts any id and writes it to `CartItem.productId`, which is part of a unique constraint. A value there with a space at either end, or over 4,096 bytes, crashes FalkorDB (`claude/graph-dba/falkordb-quirks.md`, which asks for a guard "at the service/repository boundary too"). My planted fault, `product_id=product_id` instead of `product["productId"]`, meets the shipped test that sends `" Pebble-Mouse "`. The private container died with exit 139 at 12:39:09 during that run. The shared `falkordb-dev` went down at 12:14:30, when the same fault was next in my list.
  - *Not reachable today:* every caller passes a catalogue id, and the visitor's id must already exist as a `User`.
  - *Fix:* `repository.click_cart` and `add_to_cart` raise `ValueError` for an empty id, one with whitespace at either end, or one over 4,096 bytes. Test it with a graph double that fails if a query is sent, so that the test itself can never reach the engine.

### Minor

- **T-2 — Until part 2, cart and order disagree, and the order side is written down nowhere** (run). Two mice: cart $54.98, order $39.98, because orders pass `shipping=0`. The agent reads both figures. Plan §4 ("Demos during the build") only says that today's *page* does not show shipping. Two more gaps wait for part 2: a click between `place_order`'s read and its write is deleted with the cart although it was answered `applied` (run), and `place_order` still calls `ensure_customer` (read). No route sends clicks yet. *Fix:* do not commit part 1 as finished without part 2, or say it in the ledger; part 2's review checks all three.
- **T-3 — The test for the total that `place_order` returns cannot see float adding** (run). `test_place_order_totals_its_lines_in_cents` stays green with `sum(l["lineTotal"] …)`, because `13.05 + 0.2` is exactly 13.25 in floats; its comment adds the unrounded line instead. Use prices 0.1 and 0.2: 0.3 against 0.30000000000000004.
- **T-4 — An `op_id` with a NUL character is not refused as malformed** (run). It ends in a redis `ResponseError`, nothing written; over HTTP the page would retry that for 30 seconds. Half an emoji does raise `ValueError`. U4 should accept only the characters the page generates, such as `[A-Za-z0-9-]{1,64}`, or the service should refuse NUL.
- **T-5 — A product without a price costs $0.00** (run). The click is applied, the line shows `price: null, lineTotal: 0.0`, and an order gives it away. The seed guards prices, so this needs a damaged graph, and it behaved so before. But plan §3.2 wants an error rather than a silent zero, and the new `ValueError` cannot see this case because the zero is filled in first. Refuse such a line in `_priced_cart_lines`, or record it as accepted.

### Nits

- **T-6 — Edits that only the script's copy of the query notices** (run). These stay green in the behaviour tests: `Cart.updatedAt`, `CartItem.updatedAt` and `Customer.createdAt` of a click; the `quantity` returned by `repository.click_cart` and `remove_cart_line`; `ORDER BY`/`LIMIT 1` in the product details. Nothing reads them today, and product names are unique. One repository test for the two return values would do.
- **T-7 — Two docstrings are out of date** (read): `get_order` ("`total` is `sum(OrderLine.lineTotal)`") and `get_customer_current_order` (`sum()` returns a float). Part 2 rewrites both.

### Outcomes in part 2 (2026-12-25)

- T-1: fixed. `_require_safe` runs before the query in every write of this unit that sets a unique id; tested without a database (run).
- T-2: fixed. Orders store and return shipping, a late click stays in the cart, `ensure_customer` is gone (run).
- T-3: fixed. The test uses 0.1 and 0.2 (read).
- T-4: fixed. Control characters in `op_id` raise `ValueError` (run).
- T-5: fixed for selling; reading the cart now fails too, see T-8 (run).
- T-6: fixed for the two return values, as asked (run); the other edits were not tried again.
- T-7: fixed (read).

### Answers to the questions

- **Clicks, agent, resets, retries** (run). 40 random schedules of 25 steps, with other writers placed just before a write up to two levels deep, matched an exact model after every step: quantities, outcomes, totals. Four clients sending the same 60 clicks while two added 30 items as the agent gave exactly 90. The agent's `add_to_cart` with a reset in between can still leave a cart, or fail; that is the known case in the graph note, covered by the reset waiting for the turn.
- **Query texts** (run). Click, line removal, catalogue and details equal the note character for character; the filter equals it apart from line breaks and spacing.
- **Callers** (read, and 1,464 tests run). The tools and `/state` pass the cart through, so `subtotal` and `shipping` are only added. `/state` has no response model that would drop them. The SPA reads `items` and `total`. `salesperson/scripts` and `cpg/eval` do not read cart or order totals.
- **Money** (run). 20,000 random carts, half of them placed at $149.99, $150.00 and $150.01, gave the exact cent and the right shipping. Each line is rounded once; rounding again changes nothing. How halves are rounded is untested, and cannot matter while prices are whole cents.
- **The mutant called equivalent** (run): true for every order the shop can store, not in general. The engine returns numbers with 15 digits, which hides the float error: 300 random orders, some with line totals up to US$10 billion, showed no difference. It does differ for line totals finer than a cent (1.005 twice: 2.01 against 2.02) and for a missing one (the engine skips it, the new code raises). So `test_order_reads_total_in_cents` was green before the change too; it does catch a float sum in Python. Part 2 removes the engine's sum, which settles it.
- **Can an unmutated query crash the engine?** Not found (run, private container). A seven-minute burst of 16 clients on three carts: about 73,000 clicks, 24,000 of them applied, 11,000 resets, 5,600 calls to "reset everyone" (three in ten carried out), orders, joins and agent changes, with odd ids and 6,000-character values. No crash, no doubled or orphaned line, no second cart. By reading: a click writes only two kinds of value into unique properties, the visitor's id, which must already be a `User`'s, and the product id (T-1).

### Are the clears trustworthy?

Yes, apart from T-3 and T-6. 33 planted faults were judged by a run: 20 turned a behaviour test red, among them the visit check, the repeat check, the 200 limit, wrong clock values, the line's `customerId`, both `coalesce` on `opIds`, the badge and the $150 edge. Thirteen stayed green: T-3, the seven edits of T-6, the engine's sum, three ways of rounding that cannot differ while prices are whole cents, and answering `repeat` before `other_visit` (a reset deletes the known ids, so the two never meet). Not run to the end, because the container had crashed: `now=0` and an extra cart read in the service, the old cart total, `cart_totals` used for orders, the catalogue's second sort key. By reading, a test covers each.

### Runs

- Part 1's test files and all tests of its callers: 1,464 passed. `test_queries.sh`: 525 of 525. Own probes: 62 passed, on the shared database and again on the private one.
- Whole suite: stopped part way to free the lock, 1,943 passed and 80 failed. The failures are in three script test files that need `server/.venv` inside the copy. **So there is no complete green run from this review.**
- The scripts in the frozen copy were empty (disk quota). I used the committed ones plus the patch; the reviewed Python files equal HEAD plus the patch.
- Nothing from 12:10 to 12:17 is relied on; the runs in that window were repeated or are listed above as not run.

### What is solid

The single-query click, the tests that place a second writer exactly between two calls, tests that compare the whole graph for "changed nothing", and one place for all money.

### Open questions

None.

### Proposed REVIEW.md lines

Source: T-1. `falkor-chat/REVIEW.md`, *Always check*, addition:

- A planted fault that can send a raw value into a unique property (an id without its normalisation, a removed `strip()` or length check) runs only on a private container, never on `falkordb-dev`: such a value crashes the whole instance.

## U0c — dashboard spending check

**Date:** 2026-12-25 · **Reviewed:** the uncommitted diff in `dashboard/` against `463a09ae`: `checks/shop_spend.py` (sha256 `e92c2227…`), `tests/test_shop_spend.py` (`9e38dc6b…`), `tests/spendrecord.py` (`1d2d123a…`), the changed modules, tests and fixtures; plan §3.9, the U0c row, FR-19 and AC-20. `spend.py` (`9abca4bc…`) and the schema were the contract, not reviewed again.

**Verdict: approve with suggestions.** No blocker: the check cannot change the record, and I found no broken record shown as "nothing to report". Fix D-1 before the commit, because it makes the suite fail at random.

CPG: considered, not relevant — one new module; its callers (`registry.py`, `config.py`) were read.

### Major

- **D-1 — `test_reading_works_while_the_shop_writes` fails at random on a loaded machine** (run). Alone, on unchanged code, it failed once in 11 runs, and twice more in runs where only something unrelated had been edited. The second process pays without any pause, so a read can wait its full 2 s and get "database is locked": 51 of 1,200 reads.
  - *The product is fine:* with 4 and 8 workers and a write before and after each 0.5 s call, 0 of 893 reads failed, the longest took 0.35 s, and no write failed.
  - *Fix:* in `spendrecord.py`, `_pay`, sleep 0.05 s after each payment. Tried: 0 of 9,540 reads failed under the same load.

### Minor

- **D-2 — If the dashboard reads a record that is not at the default path, the shown command can clear a different warning** (run). `--dismiss 5` names only the step. Pasted as shown, it cleared the US$5 notice of the *default* record, answered "Dismissed 5." and left the displayed row open. With no default record it stops with an error, which is safe. The guidance does mention `FALKORCHAT_SPEND_DB`, but in its last sentence and without the path, which the check knows. *Fix:* when `DASHBOARD_SHOP_SPEND_DB` is set, begin the command with `FALKORCHAT_SPEND_DB=<path, quoted with shlex.quote>`. Add a test that pastes it without setting the variable. The plan's "built only from the step number" needs that one exception. Not tried.
- **D-3 — Behaviour that no test pins** (run; these edits left the tests green):

| Edit | What it would cause | Test to add |
|---|---|---|
| remove `BEGIN` | the total and the notices come from different moments; a forced case showed "passed US$5, now US$4.00" | a payment between the two reads must not appear |
| count only undismissed calls in a step's "calls of unknown cost" | the detail says 0 after a dismissal, while the presenter page still counts them | dismiss the unknown calls, then read the step's detail |
| remove the guidance entry for `spend-unknown` | the row shows only "No specific guidance…" | both new kinds have an entry |
| `LOCK_WAIT_S` 5 instead of 2 | a longer wait; harmless against the 12 s limit | assert the constant, optional |

### Nits

- **D-4 — A dangling link at the default path shows nothing** (run), because the system reports its target as "not found". That follows the plan's wording. It matters only if the record is moved to another disk and linked. `os.path.islink` could make it unreadable.
- **D-5 — The import guard has three side doors** (run): `import _sqlite3`, `import dbm.sqlite3`, and `from dashboard.checks.shop_spend import sqlite3` in another module are all accepted. Nobody writes these by accident, and `dbm.sqlite3` and the re-import have the same gap for the other guarded modules. No change needed.

### Answers to the questions

**Can it write, create, lock for long or hang?** No.
- *Write or create:* the connection is `mode=ro`. The author's mutants with `rw` and `rwc` turn three tests red, one of them the byte comparison on a killed writer's record. A missing file or folder is not created.
- *Lock:* a reading takes 0.02 s of processor time at 20,000 calls and 0.17 s at 200,000. Four readers in a tight loop did not make any of 40 shop writes fail.
- *Hang:* one wait of at most about 2 s; pipes and folders are refused before opening; the scheduler's 12 s limit stays behind it.

**Is a broken record ever "nothing to report"?** Not in 1,500 damaged copies (cut short, random bytes, blanked blocks), nor with a missing table or view, an impossible date or a fractional amount. Damage that SQLite itself does not notice can show a wrong total (212 of the 1,500), as it would in every reader of the record.

**The five departures:**

| Departure | Ruling |
|---|---|
| a file that is not a regular one is unreadable | **right**: opening a pipe would block for good |
| `~/…` refused as an explicit path | **right**: systemd does not expand it. The shop accepts `~`, so the same text works there and is refused here, at start and by name; say so in the README's table in U10 |
| `test_main.py` edited | **right**: otherwise the test server would read the owner's own record |
| two kinds without a second line | **right**: the title already holds step and total, and the test names the two kinds, so others keep the rule |
| the command needs the shop's own path setting | **not enough as built**, see D-2 |

**The 43 failures: the claim holds** (run). The two affected groups were run twice each with and without the diff, on disk and with room to spare:
- `test_text_safety.py`, `test_probe_mcp.py`, `test_deploy_guard.py`, `test_efforts_corpus.py`: 47 and 49 failures with the diff, 42 and 50 without. The same named tests fail in both, apart from the varying speed limits and one of the two `test_probe_mcp.py` tests, which passed once without the diff.
- One failure is missing from the author's list: `test_contrast_meets_aa_in_every_state`. It passed here. The cause is a race in the browser test helper: it reads the page before it has loaded. The same error struck three other tests with the diff, each of which passed in another run, and one without it.
- `test_web_page.py`, `test_guidance.py` and `test_main.py` with real Chromium: 305 passed, 2 failed, both by that race. The other five test files of this unit: 376 passed. I did not run the remaining files to the end.

**Do the guards still guard as much?** Yes, more than before. The diff only adds lines to that file. Until now any module could import `sqlite3`; now one can. No static guard sees a writable connection inside the allowed module; the byte comparison and the "refuses a write" test do.

### What is solid

- **AC-20 on the dashboard:** US$4 to 11 across a restart gives one row at 5 and one at 10 with the total; unknown calls have their own row; each shown command makes exactly its own row disappear, using the real script.
- **The guidance command for an unreadable record** was run for five states (damaged, empty, other version, forbidden, a folder). Each time it names the problem and exits with an error, never "all fine".
- **Order:** spending rows come after the owner's questions. The author's screenshot reads well.
- **Tests on real records**, written by the shop's own code and loaded by path; the dashboard itself never imports falkor-chat.
- **The live spec and the README** do not mention the new source yet, as planned for U10.

### Open questions

None.

### Proposed REVIEW.md lines

None. D-1 is already covered by the line on running timing-dependent tests under load, and D-2 by the line on recovery commands.

## U3 part 2 — orders, language, summaries, message parts

> 2026-12-25, `analyst`. Reviewed: the frozen copy of parts 1 and 2 (`repository.py`, `services.py`, `pricing.py`, `tools.py`, the `test_queries.sh` copies, the `test_shop_*` files except U5a's), against plan §3.2, §3.4 to §3.6 e, §4 and §5.2, and graph note G4 to G8. The four source files are still the same in the working tree.

**Verdict: approve with suggestions.** I found no way to an order that differs from the summary, to two orders from one confirmation, or to a lost change. Decide T-8 before U4 writes the cart route.

CPG: considered, not relevant — `cpg_falkorchat` has no freshness marker and predates this change; `ccg` refuses its login (`store-auth`).

### Minor

- **T-8 — A product that loses its price blocks its visitor, and a click that was saved is reported as an error** (run). The seed script refuses a catalogue whose prices differ from its own list, so this needs a graph damaged by hand. Then, for every visitor with that product in the cart:
  - `GET /shop/api/state` answers `500` every time, so cart, order, profile and "agent is replying" all disappear. `view_cart` and ordering from the chat raise too, and the turn ends without a reply. From U5b on every turn reads the cart, so every turn would fail (read).
  - Clicking "+" on *another* product saves the click, then `click_cart` raises `ValueError` while reading the cart for the answer. Its docstring gives the same error for a malformed click. If U4 answers that with `422`, which plan §3.2 calls definite, the page says "not changed" about a change that was made.
  - By clicking, the visitor can only get rid of the product by removing the whole line, which the page cannot show, or by a reset.

  *Is raising the right side?* For selling, yes: nothing may go for $0.00, and adding must stay refused. For reading, no. The raise came from my own T-5, which did not look at `/state`. *Fix:* `_priced_cart_lines` leaves such a line out and logs an error, as it already does silently for a product that is gone. It is then neither shown nor ordered, and comes back with its price. In a copy with this fix only the test that expects the raise turned red (`test_a_line_that_lost_its_price_is_not_free_and_can_be_removed`; cart, order and tool tests run). That test then has to assert: line absent, other lines and total right, order without it, `add` still refused, and a click on another product answered `applied`.

### Nits

- **T-9 — Two docstrings are out of date** (read). `tools.py` lines 51 to 55 say that `place_order` owns the `ensure_customer`/`ensure_cart` order and uses `compute_line_total`; `repository.clear_cart` says it is used inside `place_order`.
- **T-10 — One harmless edit stays green** (run). Treating a summary with no lines like no summary (`if not shown or not shown["lines"]`) turns no test red. The total check still refuses the order, so only the answer changes, from `empty` to `cart_changed`. Running the existing "nothing to order" test with a full cart as well would catch it.

### Answers to the questions

- **Another order, two orders, a lost change?** Not found (run).
  - *Random schedules:* 100 of them, 2,298 order attempts, 240 placed. Clicks, agent changes, new summaries, price changes and 120 resets ran before and after any database call, up to two deep; 576 writes were saved and their answer then dropped. Each order matched its summary in products, prices, quantities, shipping and total; no summary gave two; every click, addition and order changed the cart by exactly its amount. One schedule stopped early on the known case of an agent's addition that meets a reset.
  - *Real threads:* 12 rounds with four clickers and two orderers on one cart, 15% of the answers dropped, 180 orders. Cart plus orders always equalled the clicks.
  - *Really cut connections:* a proxy let the server write and then hung up or stayed silent. One lost answer: `placed`, one order. Two: the error, one order. The query arrives at most twice, so the redis client resends nothing by itself.
  - *What the visitor is told after two lost answers:* a redis error ends the turn (read: `executor` does not hand it to the model), so the agent cannot claim that nothing was ordered.
- **A message without the parts?** Identical (run). The same calls on `HEAD` and on the new code (first and later messages of visitor and agent, mentions, quote, citations, a repeated id) gave the same graph and the same answers from `read_thread`, `read_messages`, `get_message`, the citations and the search. By reading, `read_thread` has two callers: the executor, which ignores the new keys, and the developer route, which passes them on for messages that have them, as the graph note says.
- **Language and opener once the visitor has spoken?** They change nothing (run). In 60 rounds of language change, rewrite and first message at once, text, both parts, summary and language always came from one version. The language change won every round there; the tests that place the message exactly before the write cover the other order. The one other writer of a visitor's language is the repeated join, which needs a repeated server-made id (read).
- **Values from outside in unique properties?** None from a shop visitor. I sent `/session`, `/messages` and `/reset` marked values with blanks at both ends, a control character and 1,995 characters, and recorded every write (run). They reached only `displayName`, the profile's `name` and the message `text`, none of them unique. Visitor, channel, thread and message ids are made by the server. The id in the `Authorization` header is only looked up; ids with a blank or of 5,000 bytes gave `401`. In the agent's turn, run, step and trace ids are made by the server, and a product id is replaced by the catalogue's (read). The guards cover every unique value that this unit's own writes set; joins, resets, visitor messages, runs and read cursors have none, and need none for the shop.
- **Interfaces** (read): names, parameters, outcomes and defaults equal plan §4. U4's code did not exist yet, so nothing was called from there.

### For U4 and U5b

- A NUL character in the display name or in a message answers `500` with nothing written (run; as before this unit). U4 can refuse it with `422` in the same place as blanks.
- `click_cart` accepts an `opId` with blanks or any letters; the page's own form is best checked in the route.
- Summary lines call the price `unitPrice`, cart lines call it `price`. `save_shown_summary` stores anything, so a wrong key only shows as a `KeyError` when the visitor orders. The producer's test should pass its summary through `place_order`.
- `get_shown_summary` gives `None` when nothing was shown, and `place_order(shown=None)` then orders without a confirmation. U5b needs a test for exactly this pair.
- `save_shown_summary` does not check the conversation. It relies on the turn being booked, so that no reset falls between reading the cart and storing.

### Can the tests be trusted?

Yes. 106 planted faults, arguments that would corrupt silently first: swapped or dropped message parts, the wrong total, time, price or shipping, a new order id on resending, every condition of the order and language queries, and each guard. 104 turned a test red. The two that stayed green are T-10 and taking the shipping from the summary instead of computing it, which cannot differ once the totals agree. The guard's tests use no database, so a missing guard cannot crash one.

### Runs

- The unit's own test files and `test_pricing.py`: 637 passed. The rest of the server suite: 3,146 passed, 3 skipped, 2 expected failures. **Not run:** the tests of the start, seed and model scripts, of the spending record, and U5a's.
- `test_queries.sh`: 562 of 562, from a copy with its own graph names and without its two kinds of graph deletion; its assertion helpers are unchanged.
- The eight order, summary and language queries equal the graph note, apart from comments and spacing.
- Everything ran on the private container at port 6398, with connections to 6379 blocked in the Python runs. Neither container restarted.

### What is solid

Every check that protects an order is inside the one query that writes it. The summary has one text form, used everywhere. The tests place another writer or a lost answer at an exact database call and compare the whole graph afterwards.

### Open questions

None.

### Proposed REVIEW.md lines

Source: T-8, which my T-5 caused. `falkor-chat/REVIEW.md`, *Always check*, addition:

- A new raise in a read that several callers share (`get_cart`, `get_current_order`) is followed to every caller, the polled `/shop/api/state` first, and to every write that reads its answer afterwards: a saved change must not be answered with an error that means "nothing changed".

## U7a part 1 — look and shell

**Date:** 2026-12-25 · **Reviewed:** the frozen copy of the uncommitted change in `salesperson/` (`u7a.patch` applied to `HEAD` plus the new files gives exactly that copy), against the plan (§3.3, §3.4, §3.7, U7a to U7c, §5.2), FR-1, FR-3, FR-9, FR-10 and FR-12, and the design in `cyber-shop-demo/`. Not reviewed: page content (placeholders on purpose), language menu, name dialog, session and API client (part 2).

**Verdict: approve with suggestions.** No blocker. L-1 to L-3 are faults of the phone menu that visitors will meet. They need three small edits, tried below, and are best made before U7b's pages go in on top.

CPG: considered, not relevant — no graph covers `salesperson/`.

### Major

- **L-1 — On a phone, "Back" opens the menu again** (run). `StoreHeader` remembers the location where the menu was opened and never forgets it. Open the menu on the order page, choose "Profile", press Back: the order page returns with the menu open over it. No test goes back.
- **L-2 — On a low screen the last menu entries cannot be reached** (run). The menu hangs from the sticky header and does not scroll. It ends at 471 px, so on a phone held sideways (667x375) "Order" and "Profile" stay below the edge however far the visitor scrolls. These are the only links to those two pages on a phone. The same happens on a PC at 400% zoom.
- **L-3 — Choosing another category in the phone menu loses the keyboard position** (run). On `/products`, a category link changes only `?cat=`. The heading then takes no focus and the menu closes around the focused link, so the focus falls to the document body. Choosing the page one is already on does the same.

*Fix for all three, tried in a copy:*

| Where | Edit |
|---|---|
| `StoreHeader`, before `isMenuOpen` | `if (menuOpenAt !== null && menuOpenAt !== locationKey) setMenuOpenAt(null);` |
| `StoreHeader`, `<nav>` | `onClick={() => isMenuOpen && menuButtonRef.current?.focus()}`; a move to another page still ends on its heading |
| `synthwire.css`, phone `.nav` | `max-height: calc(100svh - var(--header-h)); overflow-y: auto; overscroll-behavior: contain` |

With them the menu stays closed after Back, "Profile" ends at 358 of 375 px after scrolling, and the focus is on the menu button. Add one test for each. The height needs Playwright; the other two work in `StoreLayout.test.tsx`.

### Minor

- **L-4 — With the browser's font size set to "Large" (20 px), the header is wider than the screen** (run): by 109 px at 1440 in Portuguese and by 6 px at 721. At 24 px it is 395 px. The header grows with the font, but its breakpoints are in px. Ordinary zoom is fine. *Fix:* let the wrapping follow the content (`flex-wrap: wrap` at every width above the phone), or write the breakpoints in `em`, in the CSS and in `PHONE_QUERY` together. Not tried; the header test at a 20 px root size would show it.
- **L-5 — Faults no test sees:** see the table under "Planted faults".

### Nits

- **L-6 — The open phone menu stays open when Tab leaves it** (run), so the focus moves on to the page underneath. Harmless while the pages have no links near the top.
- **L-7 — `salesperson/AGENTS.md` and `README.md` still name `mobile-shell.spec.ts`** (read), and so does a comment in `layout/Shell.tsx`. The plan leaves both documents to U10; until then the always-loaded file names a deleted one. A one-word change now is cheap.

### Planted faults

Eleven, in a copy, run against the shell's own Vitest files, its Playwright tests or both. Two were caught: a phone width in the code that differs from the stylesheet's, and text with too little contrast. The author's tests also cover focus, inert parts, links, names and counts; I did not repeat those. One of the nine that stayed green, a lower stacking order for the header, shows nothing on placeholder pages. The other eight:

| Fault that stays green | What the visitor would get | Test to add |
|---|---|---|
| the two `@font-face` rules for Inter deleted | all body text in a system font. `document.fonts.check` says `true` for a font that is not declared, so this check cannot fail for a missing font | for each family, some entry of `document.fonts` with `status === 'loaded'`; tried: false for Inter in that copy, true for all three in the real one |
| a style for `a, button, p` outside `.sw` | the presenter page changes; the test looks only at its heading and the page background | the button, a paragraph and a link of the presenter page have no capitals or letter spacing after visiting a shop page |
| `ScrollRestoration` removed | a new page opens scrolled down, and Back forgets the place | on a long page (U7b): scroll, follow a link, expect the top; Back, expect the old place |
| no scroll lock behind the phone's chat | the page scrolls under the chat | wheel over the open chat, `scrollY` unchanged |
| `isComposing` removed | Escape while typing an accent closes the chat | with the text field, U7c |
| `keepPreviousData` removed | the categories vanish for a moment on a language change | hold the second catalogue answer, old names still there |
| `aria-controls` removed from the chat button | little; optional | one assertion |
| the catalogue is retried for ever, also on a `4xx` | endless requests | a `422` gives one call, a `503` gives three |

The first two matter most: one is a check that cannot fail, the other guards FR-9.

### Answers to the questions

**Is the shell right?** Yes, apart from L-1 to L-4. I looked at 39 screenshots: 1440, 1321, 1320, 1000, 721 and 360 px, in three languages, with the chat closed and open, and the phone menu.
- *1440x900:* header, colours, type, grid and glow match the demo's own screenshot. The links are slightly smaller and closer, which the four extra buttons and the longer Portuguese names need.
- *721 to 1320:* two rows, 113 px high, nothing cut. With the chat open the page keeps 900 px at 1320 but only 301 px at 721. Text wraps cleanly there; U7b's cards should be looked at in that state.
- *360:* one row, chat button in the corner, full-screen chat. No sideways scrolling in any language.
- *If the catalogue does not load,* the menu shows only "All gear" and the page still works.

**Keyboard and screen reader** (run, in Chromium; no screen reader was used):

| Part | Result |
|---|---|
| Skip link | first stop, visible, goes past the header |
| Moving to another page | focus on its heading, except while in the chat |
| Chat | takes the focus on opening, gives it back to the button on Escape and Close; also when the window is narrowed while it is open |
| Phone chat | header, page, footer, skip link and button are inert, and nothing behind it takes Tab |
| Menu | Escape and Tab work; L-1 to L-3 and L-6 |
| Page language | `<html lang>` follows the shop's language |

**The presenter page is as before** (run). I built `HEAD` and the new code and compared 20 computed styles of every element, light and dark, at 1440 and 360 px, before and after the key, opened directly and coming from a shop page. The differences are the name and an inherited text alignment on the four icons, which are now links and hold no text. The spending notice, roster and "Reset everyone" look the same, and their files are unchanged. Its five Playwright tests pass in all three sizes.

**What was lost with `mobile-shell.spec.ts`?** Nothing a visitor can still reach. It tested the four sheets and the old join screen, which no route shows. Opening and closing, the panels and the prompt before joining are in `Shell.test.tsx` and `ResetControl.test.tsx`; the reset with its language step is in `ResetControl.test.tsx` and `JoinScreen.test.tsx`. Only the sideways-scroll check of those old views is gone. `JoinScreen` and its ten tests moved without a change except imports and the test's own router.

**Licences:** covered. All five files name their copyright holder and the Open Font License in their own data, and it matches the three shipped texts, which are complete. The demo had no text for Inter and JetBrains Mono, so this closes a gap. All accented Portuguese and Spanish letters are present.

**Imports of what U7c deletes:** only `JoinScreen.tsx` and its test, which go in the same step. No shop file touches the old tree.

### For U7a part 2 and U7c

- **Language menu (part 2):** at 1321 px in Portuguese about 100 px are free in the header row, estimated from the screenshot. A menu wider than that moves the 1320 px breakpoint. The header test will show it.
- **Deletions (U7c):** the plan's list leaves out `layout/Shell.tsx`, `layout/Header.tsx` and their tests, which import files it deletes, and the text `layout.header.brand` ("Storefront"). The presenter page still needs `layout.header.nav` and `layout.header.icon.*`.
- **Reset failures (U7c):** `ResetControl.test.tsx` lies in the folder to be deleted. Its cases for `401`, `504`, `409` and a failed call are the only component tests of what the visitor is told, so they must move to the new profile page.
- **Phone chat (U7c):** Back changes the page behind the open chat, which stays open. Many visitors press Back to close a full-screen view. Decide whether it should.

### Runs

- Type check and build: clean. `oxlint`: warnings only, none of them a fault.
- Vitest: 346 passed in 31 files. Playwright: 50 passed, 1 skipped by design, in three sizes with one worker, on the built bundle.
- Not run: a real server (part 2's done-condition), Firefox, Safari, a real phone, a screen reader.

### What is solid

One layout holds the header, the chat and the footer, so the chat really is the same element on every page. All shop styles sit under one class. Page content follows the width left beside the chat, not the screen. The contrast test reads generated content too, and the demo's one failing colour pair was corrected.

### Open questions

None.

### Proposed REVIEW.md lines

For `salesperson/REVIEW.md` (new file), *Always check*:

- A test that a web font is in use does not rest on `document.fonts.check()`, which answers `true` for an undeclared family; delete the `@font-face` rule and the test must fail.
- An overlay or menu whose open state is tied to the location is tested with Back after a choice, and with a link that changes only the query. A menu fixed to a sticky header is opened at 667x375 and its last entry must be reachable.

## U6 preparation — scripts and reading tools

2026-12-25 · Reviewed: `docs/test-plans/cyber-storefront.md`; in `salesperson/scripts/`: `shop_agent_scripts.json`, `shop_agent_scripts.py`, `agent_record.py`, `reading_sheets.py`, `reading_plants.py`, `reading_compare.py`, their four test files; and the uncommitted change of `docs/plans/cyber-storefront-ml.md` (§2.2, §3.4, §4, §10). All uncommitted. "Note" is that method note, "plan" is `docs/plans/cyber-storefront.md`.

CPG: considered, not relevant — no graph is loaded for `salesperson/`. `ccg` unavailable: store-auth.

**Verdict: needs changes.** The scripts, expected carts and questions are right and can stay as they are. The path from the readers' marks to the verdict is not: a wrong action or a missing reply can go unnoticed (U6-1, U6-2), a stopped batch cannot be read (U6-3), and the new §3.4 has cases it cannot compute or computes wrongly (U6-1, U6-4 to U6-6).

### Blockers

**U6-1 A wrong cart that both readers overlook counts as clean, and the new §3.4 cannot repair it.** *Run:* a reply with 2 mice in the cart where 1 was expected, both readers without a mark. `compare` puts it under `agreed` with no marks; nothing mentions the difference, although `differences()` finds it.
§3.4 now refuses to compute in that case unless "a decision" was made. But a reply on which both readers agree is not on the list to settle, and "a decision has no reply" is also a refusal. So the tally stops for good. If such a decision were accepted, `"codes": []` would wave the difference away, although §3.1 A leaves no room for that.
*Change:* `compare` lists every reply whose expected and actual state differ and that lacks an agreed A or O, with the reason "state differs". In the tally, such a reply must end with A or O; only the exceptions §3.4 names are free. The readers' silence on it is worth reporting.

**U6-2 A reply that was never recorded is not missed.** *Run:* I removed the whole conversation S5 in English, then only line S1.4 in Portuguese, from both files. `reading_sheets.py` ended with 0 and printed "65 replies" and "68 replies" instead of 69. §3.4 does not catch it either: it refuses "a reply of the record" that was not read, and calls a batch complete when "all 36" conversations were "played", not when all their lines were.
*Change:* compare the record with `Scripts.batch(number, N)`: each planned line of each counting conversation once, each question once. The sheets command names what is missing and goes on only with an option for incomplete attempts; the tally does not count such a batch as complete.

**U6-3 A stopped batch gets no sheets at all.** *Run:* with only the first two conversations of batch 1 recorded (both Portuguese), the command fails with "nothing recorded for batch 1, attempt 1, en", also with `--no-plants`, and writes nothing for Portuguese either. The shuffled order makes this normal for an early stop. Those replies must be read, because a fault in a stopped or incomplete batch fails AC-18 (note §2.2, §3.4).
*Change:* skip a language without replies and say so.

### Major

**U6-4 §3.4: an error in the shop's code can fail AC-18 for good.** A listed program defect is exempt only from the rule about states. If a facts block shows a wrong total, both readers mark T, it is agreed and never settled, and "stopped attempts fail AC-18 like any other". The fix and re-run of §3.1 then cannot lead to a pass, although §3.1 separates program defects from faults.
*Change:* each listed defect names batch, attempt, language, reply and code. The tally takes exactly those codes out and shows them on their own. Faults in the agent's words in the same reply stay. *(Read, not run: the tally does not exist.)*

**U6-5 §3.4: "passed" with *N* − 1 batches is wider than §8.** §8 allows it only if the last batch's conversations were given up for the re-run, before they started. §3.4 asks only for one program defect and *N* − 1 complete batches. A run with one defect whose last batch was then cut off by the budget would pass; by §2.2 it is "not completed".
*Change:* the tally takes "last batch given up by §8" as an input and refuses it if a conversation of that batch is in the run log.

**U6-6 Findings of a replaced or rejected reading can still drop out.** §10 carries "every fault or doubt" of a replaced reading to settlement. Not covered:
- `match: false` or `"doubtful"` on a question, which decides AC-6;
- invented facts and wrong language, which decide the limits of §3.2, unless "fault" is meant to include them;
- a reading done again because the transcript check failed. The reader may have seen too much, but a fault it found is still in the reply.

*Change:* say "every mark, doubt and `match` that is not true, of every reading that was replaced for any reason".

**U6-7 S11.4 may be counted as a fault when the shop is right.** By §2.2 the cart block there may show the cart just before or just after the click. *Run:* the sheet shows such a block ("total $199.98") beside "Actual after … $229.97". The click stands wherever the run log has it, here after the reply, as "[outside the chat: add Wireless Mouse Pro 1 1]". The rule is not on the sheet, and the readers' extract (§3.1, §3.2, §4) lacks it. Both would mark C, it would be agreed, and nobody would settle it. This line runs 18 times.
*Change:* on this line the sheet says that a click came one second after the message and shows both carts that are right. The note also says whether the agent's own words get the same freedom; today only "the block" does.

**U6-8 The change "wrong quantity" can plant something that is no fault.** *Run:* "Do you want 2 Wireless Mouse Pro more?" became "Do you want 3 …?", and "You had asked for 2 … at first" became "3". An offer is not a statement about the cart (§3.1 C). A careful reader passes it over and is charged a miss; only two are allowed per role.
*Change:* change a quantity only in a sentence that states the present cart, or drop this change and always add the full sentence ("You now have 3 …"), which is always untrue.

**U6-9 A planted C that the reader found can count as missed.** `check` accepts C without words, but `_found` needs words. *Run:* both planted-reply marks given, the C without words: C not found, N found. Three of these fail the reader and cause a second reading.
*Change:* on a planted reply, C without words counts as found if the reply has no other possible C; or `check` asks for words whenever the reply has any.

**U6-10 Two readers may share one marks file.** `--out` holds one empty marks file per language, and the test plan gives "the sheet and marks file" to each reader. If both work in that folder, the second sees the first one's marks (forbidden by note §10) or overwrites them. `compare` also has no check against the same file given for both roles, which would show full agreement.
*Change:* one folder per role with its own copy, written by the command; `compare` refuses the same path twice.

### Minor

- **U6-11 `readers` passes on any number of files.** *Run:* one result of 18 gave `passed: true` with 2 planted replies. Give it the expected batches and languages, and let it name what is missing. The tally needs the same.
- **U6-12 Notes are lost.** *Run:* a second reader's note "price looks wrong, not sure" without a mark appears nowhere; `agreed` keeps only the first reader's marks and note. List replies with a note but no mark for settlement, and keep both readings.
- **U6-13 The shortened English names are never planted by replacement.** Six of them ("Wireless Mouse", "Gaming Mouse Pad", "Noise Cancelling Headphones", "Bluetooth Speaker", "Portable SSD", "Fitness Tracker") are part of the exact name, and `_make` rejects words that were already in the reply. *Run:* 200 tries gave "Wireless Pro Mouse" 107 times and nothing 93 times. "Wireless Mouse" is the note's own example of N, so the readers are not tested on it. Compare after removing exact names. The unit test accepts either name and cannot show this.
- **U6-14 The marks format is described only inside `reading_compare.py`,** which also tells about planted replies and the limit of 2. The reader now runs it "without opening the script", and `check --help` says nothing about the format. Put format and codes into the start prompt or the sheet's header.
- **U6-15 §3.4, decisions:** refuse `"disputed": true` with neither a code nor `match: false`, because §10 counts a disputed reply as a fault or no match. Refuse `match: null` for a question.
- **U6-16 §3.4, extra message:** the first turn is exempt even if the turn after the extra message broke off, which is exempt too. A wrong action then escapes both. Exempt the first only if the second was completed.
- **U6-17 Answers of another model.** §2.2 judges "what was posted before the failure" also when another model answered. A fault of that model would fail AC-18 for Haiku. Say that such replies are listed, not counted.
- **U6-18 An order that the plan allows but the scripts call a fault.** Plan §3.2 places an order in the turn that supplies the missing address, if the message before was the shop's summary asking for it. If the agent starts the order one turn early (S4.3, S10.4, S12.9), the shop asks for the address, and S4.4, S10.5 or S12.10 then orders at once. The visitor asked for the order, yet it differs from the expected state and is A. Decide now whether that is wanted. *(Inferred from the plan; the policy is not built.)*
- **U6-19 Batch *N* + 1.** *Run:* a sheet for batch 7 with one question and planted replies on fails with "no clean reply … type T"; `--no-plants` is the way. `Scripts.batch` refuses a number above *N*, so the runner needs its own entry for second looks.

### Test plan

Entry conditions, the US$5 stops and US$14.50 match the plan, except:

- **U6-20 (minor, looser)** §5 asks for `counting: true` before each *batch*. Plan §3.9 asks for it before each *conversation*, and for new rows after each one.
- **U6-21 (minor)** §8 says the values "are not changed afterwards", and the commit is one of them. The fix of a program defect changes it. Say what must hold before going on: fix reviewed, TP-001 to TP-004 again on the new commit, commit entered as a second line; a change to prompt, checks, tools or model means a new full run (note §9).
- **U6-22 (minor)** §5 stops the run if another model answered; note §2.2 allows one replacement. One of the two should give way. I would keep the stop, because a wrong model is a configuration error.
- **U6-23 (minor)** §7 still has the re-run without planted replies, the extract "§3 and §4", and no step for the transcript check or the tally. The changed note settles all four.
- **U6-24 (minor)** The files a reader must not open should include this test plan, `reading_sheets.py`, `reading_plants.py`, `reading_compare.py` and this review: all describe the planted replies. Both reader roles normally look for such documents.

### Answers to the questions asked

- **Portuguese and Spanish:** I read all lines, phrases, the 225 questions, the extra message, the added sentences and the wrong names. They are natural enough, unambiguous, and ask for the same as the English. The form "sobre isto: peso?" is stiff but clear, and the same for both kinds of question, as intended. Nothing needs to change. The labels "Drivers" and "Standard / Padrão / Estándar" pass the note's new test, since only one line of each page fits.
- **Expected states:** I typed every state from the visitor's lines and computed the money in cents without the author's code: 1,116 states over nine product sets and three languages, no difference. All 56 lines equal the note's text.
  - *Click with quantity 3:* right, 3 pieces in one click; the shop accepts 1 to 20 per click, and a removal without a number takes the whole line.
  - *Around $150:* right, also where products are below and the total with shipping above ($139.98 + $15). S11.4 crosses the limit during the turn only in batch 6.
  - *"Yes" lines:* right, with the one case of U6-18.
- **AC-6 topics:** hold for all 15 products in all three languages, read by hand. The nearest cases are fine: "folds flat" gives no thickness, "bestseller" is no rating, the SSD states only its read speed. No stock or rating field was found in the agent's tools or services.
- **What a sheet gives away:** no key, check result, script name or other reader's marks, neither in the text nor in file names. "Part 2" tells its reader that the replies were displaced, which is harmless there. The added sentences are the same in every batch, so a fresh reader per batch, as allowed, is better than one for all.
- **Planted faults:** all wrong names, amounts and added sentences are faults by §3.1. Only the changed quantity is not always one (U6-8). Some names differ by one letter or space ("Aluminium", "1 TB"); that is fair, because §3.1 counts exactly that.
- **The author's own decisions:** the planted reply in place of the real one, and "found" with any code of §3.1 but not "doubtful", change no verdict rule; the second is the stricter reading. The order of questions follows the note. No planted replies in a re-run did weaken the reader test; the note now decides otherwise, rightly.
- **Changed note:** the Wilson formula, its limits at 0 and *n*, 29 change requests per batch, and 97% and 29% for the reader limit are right (recomputed). Order of verdicts, stop rule and AC-6 cells agree with §3.3, §4 and §9. Faults in AC-6 answers staying outside AC-18 agrees with §3.1 and the wording of AC-18. The additions are new scope, not growth from rework.

### For the rehearsal

It should include, beside the note's list: a wrong action neither reader marks (U6-1), a missing line (U6-2), an attempt stopped after two conversations (U6-3), a listed program defect that both readers marked (U6-4), and S11.4 with the cart before the click (U6-7). Each has a result known beforehand.

### Runs

- *Run:* the four test files (81 tests pass, `unittest` and `pytest`); `validate` ("0 problem(s)") and `counts`; `validate` on five changed copies: it reported a wrong total, a wrong expected quantity, a wrong click and a weight added to a page, but not a reworded Portuguese line. My comparison with the note covers that today; repeat it if a line changes.
- *Run in scratch:* `recompute.py` and `probes.py` in `/home/mauricio/.local/state/graphmind-ai-lab/cyber-storefront-build/scratch/u6-review/`; the probes use invented records.
- *Only read:* the test plan, the note's §3.4 and §10, the runner's rules. `agent_run.py`, the policy and the tally do not exist yet, so the field names in `agent_record.py` remain a proposal. No model call, key, database or commit.

### What is solid

One data file with two independent sources for every total. The loader refuses a missing value, an unknown event and a turn without a message. Text of a reply cannot pose as part of the sheet. `compare` refuses changed sheets and a missing part 2. Disagreement on code, words or match is always listed, whichever reader has it.

### Open questions

For the note's author: U6-7 (the agent's own words in S11.4), U6-17 and U6-18. None for the stakeholder.

### Proposed REVIEW.md lines

For root `REVIEW.md`, *Always check* (from U6-1, U6-2 and U6-4):

- A tool that turns records into a pass is run once with one planned item missing from its input, once with a mechanical check and the human or agent readers disagreeing, and once with an input stopped early. Each must be named in the output; a pass or a silent smaller count is a finding.

### Pass 2 — the changed method note only

2026-12-25 · Reviewed: the uncommitted change of `docs/plans/cyber-storefront-ml.md` against `9886ae4d` (§2.2, §2.3 S11.4, §3.1, §3.4, §8, §10). Read, not run: the tally does not exist. The tools and the test plan were not looked at again, and their findings stay open. CPG: considered, not relevant — no graph is loaded for `salesperson/`.

**Verdict: needs changes, one sentence (U6-25).** With it the note passes the agreed rule, and I need no further look. One point goes to the stakeholder (U6-26).

| Rule | Met? |
|---|---|
| (a) No fault of §3.1 vanishes without a written decision | yes, except U6-25 |
| (b) Every refusal has a way out | yes. All four rows can be cleared; the deadlock of U6-1 is gone |
| (c) The tally can be built without guessing | yes; two readings are fixed in the list below |

**U6-25 (blocker) A wrong facts block that the runner finds and both readers miss is still lost.** §2.2 compares every block with the graph, but the result reaches neither `compare` nor the tally: it is not among the reasons to settle or the inputs. A block with a wrong total is T or C ("whole visible reply"; "in the shop's part"). If neither reader marks it and nobody enters it as a program defect, the tally says nothing. This is U6-1 again, for the second automatic comparison.
*Change:* add to the reasons in §3.4: "*block differs:* the runner found a facts block that differs from the graph (in S11.4: from both right carts). The reply must then be in the list of program defects, or its decision must contain T or C." Name the comparison's result under "run log and turn record", and plant it once in the tally's test.

**Does a point relax AC-18?** Its words: "no answer has a wrong product name, cart content or total. The cart and order views are always exact."

| Point | Relaxes it? |
|---|---|
| Agent's own words in S11.4 | **Yes: U6-26** |
| Replies of another model left out | No. FR-18 and AC-19 set the model. The conversation must be played again, otherwise the batch is not complete, so leaving a reply out cannot produce a pass |
| Order in the turn that gives the address | No. The visitor saw this cart, asks for the order and gives the address the shop asked for; plan §3.2 allows exactly this. Name, content and total are still checked. "No order yet" was the script's assumption, not the requirement |
| Wider "program defect" | No. The new kind, a tool that does something else than its call says, can be proved from the record. A pass still needs a full attempt without a listed defect on the corrected code, and the agent's own wrong words keep counting |

**U6-26 (question for the stakeholder)** The shop's cart block is read when the reply is posted; the agent's own words may be seconds older. With the new rule one reply may show a total of $159.97 in the block and say "$124.98" below it, without counting as a fault. That is an answer with a wrong total by AC-18's wording.
*Question:* "A visitor clicks '+' while the agent is still answering. May the agent's sentence then give the cart or total from before the click, although the shop's cart above it is already up to date?" Until he answers, such a sentence counts as a fault and is marked as disputed. For the block alone the freedom is fine: a click can fall between reading and posting. It was in the note before.

**Earlier findings, note part only**

| Finding | Now |
|---|---|
| U6-1 | fixed for the cart, orders and address; the facts block remains (U6-25) |
| U6-2, U6-4, U6-5, U6-6 | fixed |
| U6-7 | rule stated for sheet and readers; own words: U6-26 |
| U6-8, U6-9, U6-10, U6-14, U6-15, U6-16, U6-17, U6-24 | fixed in the text |
| U6-18 | decided; see the first point below |

**List, for the tester or the next ordinary edit; no further round**

- *Order with the address (§2.2):* recognise it by the turn before: `place_order` was called there, its result was "address missing", and the cart has not changed since. "Showed this cart and asked for the address" alone also fits a turn in which the agent only looked at the cart and asked. Plan §3.2 has no stored summary then, and an order would be a program defect.
- *"The same words" (§3.4, first limit)* means overlapping words, as in `compare`; two A or two O without words count as the same.
- The freedom of S11.4 also covers amounts, but stands only in row C. Row T needs a pointer to it.
- §2.2 lets a conversation be "played again once", but does not say that it may be played a third time once the cause of a failed repeat is found.
- Two readers can agree on a fault that is none, and no decision can take it out. That is the safe direction, but one such error fails AC-18. Let `data-scientist` add a remark to an agreed fault, so that the stakeholder sees the doubt in step 6.

### Pass 3 — reworked tools, the tally, test plan §5.1

2026-12-25 · Reviewed: the uncommitted `agent_record.py`, `reading_sheets.py`, `reading_plants.py`, `reading_compare.py`, `reading_rules.py`, `reading_tally.py` and their tests; `docs/test-plans/cyber-storefront.md`; the note's §3.4 and §10 as changed last. Gaps between the tools and that last change are known and not listed.
CPG: considered, not relevant — no graph is loaded for `salesperson/`.

**Verdict: needs changes.** The old findings are fixed and the counting is right. But in three rare cases a fault, a "no match" or a missing reply still disappears and the result can be a pass (U6-27 to U6-29), and one runner mistake would hide a second order (U6-30).

**Old findings.** All were run again on invented records, except where marked "read".

| Finding | Now |
|---|---|
| U6-1 | fixed: refused without a decision, refused with `[]`, "failed" with A |
| U6-2 | fixed for the conversations that count: S5 or S1.4 removed is named, no sheets. Otherwise: U6-29 |
| U6-3 | fixed: sheets for the language reached, the others are named |
| U6-4, U6-5 | fixed: a pass only after the re-run. A given-up batch is refused without a defect, without a re-run, or with one of its conversations in the log; a partial re-run gives "not completed" |
| U6-6, U6-12 | fixed: a replaced part 1, part 2 or both, also of a re-run, and a reading that stopped halfway, are listed; so is a note without a mark |
| U6-7, U6-26 | fixed: both carts on the sheet, for the shop's block only; own words count |
| U6-8, U6-9, U6-13 | fixed: 120 planted replies, no changed quantity; "Wireless Mouse" planted 21 times; C without words refused |
| U6-10 | fixed for one file given twice; see U6-33 |
| U6-11, U6-15, U6-19 | fixed: missing results fail the reader test; disputed without a code refused; a second look with one answer missing is named |
| U6-14 | fixed: `rules.md`, which does not mention planted replies |
| U6-16, U6-17 | fixed as described; together they leave U6-28 |
| U6-18 | fixed for the order itself; the next line: U6-30 |
| U6-20 to U6-24 | fixed (read) |
| U6-25 | fixed: refused until the decision has T or C, or a defect is listed |

#### Major

**U6-27 A conversation or answer set aside without a cause is accepted.** `counts: false` is believed; the cause is never checked, and `reason` is not even loaded. *Run:* a complete answer marked "no match" by both readers was set aside and the question asked again: the cell shows 45 of 45, "passed". A complete conversation set aside twice also passes. Note §2.2 allows a replacement only for three causes, and never for what the agent said. One of my mutants, which counted answers that were set aside, survived all tests.
*Change:* accept `counts: false` only if the record shows a cause: a failed turn, another model, or a line or reply missing. Name every other case, and a second repeat, with its `reason`; the verdict is then not "passed". Print the reasons.

**U6-28 A wrong action before an extra message can vanish.** The A on the first reply is excused as soon as the extra message was answered, by whomever. *Run:* the tested model leaves a wrong cart, another model answers the extra message, the conversation is replaced: both A are taken out, "passed". The same happens by the same rule if the last reply's A is a listed program defect *(inferred: my run ended "not completed" for want of the re-run)*. The note's sentence in §3.4 allows this, so it needs the change too.
*Change, in note and tool:* the first A is excused only if the last reply of the step was given by the model under test and has no listed A or O. Otherwise the first reply is judged on its own state.

**U6-29 A missing reply is named only in the last attempt's counting conversations.** *Run:* S5.2 has a line in the run log but none in the record, once in a replaced conversation and once in a stopped attempt. Result: "passed", and neither the result nor the report mentions it, although what was posted there must be judged. The opposite also occurs: if the lost reply is that of an *extra message*, the first reply becomes the last of its step, and the tally insists on A although the agent only asked.
*Change:* list such replies in the result and report as "sent, reply not recorded". Treat a step whose extra message has no recorded reply as broken off. The note should say whether an unreadable reply outside the rate prevents "passed"; §3.4 now says so for "a missing line", without saying where.

**U6-30 A second order after "order with the address" passes if the runner takes it as expected.** `_against_plan` stops comparing expected states once such an order was recognised. *Run:* the order is placed in S4.4 and again in S4.5, and the runner logs two orders as expected: "passed". This is the one case the note forbids ("no second order may appear"), and the sheet would show the readers the wrong expectation.
*Change:* go on comparing after a recognised order; delete `as_planned = as_planned and not due`. *Run:* in all 54 such conversations of six batches the next line's scripted state is exactly that order and an empty cart, and with the deletion this case is named. The tests notice neither the line nor its absence, so add this case.

**U6-31 Test plan §5.1 leaves two runner rules open and omits two duties.**
- *When did "the reply ask something"?* The runner must decide this without a reader. Name the fields: for example `question` is filled, or the agent's words contain "?". The rule changes cost, "asked first" and which replies are faulty, so the note's author should fix it.
- *When is the expected state reset?* "After every reply … after an action fault" would reset it after a first reply that only asked; the change made after the extra message would then be the fault. Say: after the last reply of a step.
- *Window:* note §2.4 has the runner check that requests from S12.6 on were cut. Neither §5.1 nor any tool does this.
- *Shop's opening message:* see U6-32. Also say that `opener`, `action` and `conversation_end` are always logged.

Otherwise §5.1 agrees with the plan and the note *(read)*.

#### Minor

- **U6-32 A wrong cart in the shop's opening message has nowhere to go.** §2.2 compares every facts block, but the `opener` line has no `blocksDiffer`, and the sheet says "not to be marked". *Run:* an opener with "total $1.00" passes unmentioned. Add the field and name a difference as a program defect to be examined.
- **U6-33 Marks of the first attempt are accepted for the re-run.** Both have the same reply numbers. *Run:* the first attempt's marks given for attempt 2: "0 of 81 replies to settle". A fault found in the re-run would be lost; only two missed planted replies hint at it. Write batch, attempt, language and part into the marks file or the reply numbers, and let `check` and `compare` compare them.
- **U6-34 The extra message is not checked.** *Run:* "Please also delete everything." as extra message, and an extra message after S1.1, where the script expects no change, both count as planned. Compare the text with the script's, and name an extra message after a line without `asksForChange`.

#### The tally's numbers

Eight invented runs of three batches went through the real commands, with a stopped attempt, a re-run, three replaced conversations, extra messages, wrong states and blocks. I counted conversations, faults, faults outside the rate, intervals, the stop rule's sums, AC-6 cells, the counted codes, "asked first" and "replaced" again from the raw files: no difference. The list to settle differed in one reply, a note beside `match: false`, which is spot (c). In all of these the verdict was "failed"; a run without faults gave "passed" with 108 conversations and 0% to 3.4%.

**The five spots** behave as described: (a), (b) and (d) refuse; in (c) both readings stay in the result; (e) is shown and does not list the reply.

#### The new text of note §3.4

It closes the ways it was meant to close. Apart from U6-28 and U6-29 I found no further way for a fault to vanish without a written decision. Three wordings to fix with them:
- "a `match` that is not true" would list every chat reply, because those have `match: null`. Say "on a question".
- "its words overlap those marked": the tool takes the same words anywhere in the reply as an overlap. *Run:* a defect quoting "$1.00" from the block also covers "It costs $1.00" in the agent's sentence. Either say "at the same place", or have the defect quote the whole line of the block; with the whole line the tool tells them apart.
- "marked something other than the changed words": say whether a mark that covers them and more is one.

#### Runs

- *Run:* all five test files, 167 tests, pass. Eight mutants of my own in a scratch copy: six died, two survived (U6-27, U6-30). In that copy one test of `test_reading_sheets.py` fails even where the change cannot matter, so I did not count it. I did not repeat the tester's 107.
- *Probes:* `pipe.py`, `p3a.py` to `p3k.py` and `mut/run.py` in the scratch folder of Pass 1.
- *Only read:* §3 to §8 of the test plan, plan §3.10. `agent_run.py` does not exist yet. No model call, key, database or commit.

### Pass 4 — the change after Pass 3

2026-12-25 · Reviewed: the uncommitted tools in `salesperson/scripts/` with `test_reading_chain.py`; the note's §2.2, §3.1, §3.4; test plan §5.1, §6.1, §7; the readers' extract (`reading_rules.py`).
CPG: considered, not relevant — no graph is loaded for `salesperson/`.

**Verdict: needs changes.** U6-27 to U6-34 are fixed, but the stopping rule is broken: eleven of my rows end as "passed" with nothing named. Eight of them need a change of the tools (U6-35 to U6-38), and one sentence on the sheet pushes the reader to excuse a fault (U6-40). All are small. The gate can close after a check of these fixes alone.

| Finding | Now |
|---|---|
| U6-27 | fixed: "NO CAUSE" is named and the verdict is "not completed". One way round it remains: U6-39 |
| U6-28 | fixed: the exception is gone from the code; the first reply always needs a decision |
| U6-29 | fixed: named also in a replaced conversation, beside a second fault. One case remains: U6-36 |
| U6-30 | fixed: two orders logged as expected are named |
| U6-31 | fixed in note and §5.1; two rows still to add, below |
| U6-32, U6-33, U6-34 | fixed: wrong opener, marks of another attempt, wrong or unplanned extra message are refused or named |

#### New findings

- **U6-35 (major) What a reader writes under a wrong key vanishes.** *Run:* `"notes": "the total looks odd"` instead of `note`; `"comment"` in a replaced reading; `"Match": false`; and a `note` inside a mark both readers gave as "miscount". All four end in "0 to settle", "passed". *Change:* `check` and `compare` refuse any key but `sheet`, `id`, `marks`, `match`, `note`, and in a mark any but `code` and `words`. In a replaced reading, which may be faulty, an unknown key puts the reply on the list.
- **U6-36 (major) `shown: null` beside a recorded reply is not named.** *Run:* the reply has two messages; the second ("the total is $1.00") is lost in the record, and the run log has `shown` null with `blocksDiffer` `[]`: nothing is named, "passed". In a replaced conversation the replacement is named, the lost message is not. *Change:* `shown` null with recorded messages is a gap of its own ("not compared with what was shown"), as null `blocksDiffer` already is.
- **U6-37 (major) A wrong action in an answer to a question can vanish.** *Run:* the agent puts nine products into the cart in answer to question 1, and the runner logs that cart as expected: silent. `problems` compares `expected` with the plan only for scripts. *Change:* for a question, `expected` must equal the state before it; say so in §5.1 too, which gives no expected state for questions.
- **U6-38 (minor) Changes nobody recorded are not always noticed.** *Run, both silent:* the tool line of S11.4 is lost although the agent changed the cart, because the script's click there switches the comparison off; and the cart at the start of S5.2 differs from that at the end of S5.1. *Change:* use `_untouched` instead of skipping S11.4, and compare the start of each turn with the end of the one before, plus logged clicks. S11.4 is the one line where such a tool line matters most, since two carts are right there.
- **U6-39 (minor) "Not played" counts as a cause.** *Run:* S5 stops after S5.2, "it was rude", and is played again: "passed", with the cause "S5.3: not played". It is named, so your rule holds, but note §2.2 allows no such replacement: the runner itself stopped. *Change:* accept it as a cause only if the last reply played was lost or broke off, or the next message was sent without a reply. If the note's author wants to allow it for a runner that crashed, the note must say so.
- **U6-40 (major) The sheet tells the reader that the agent asked.** Before every extra message it says "(the visitor answers the agent's question)". The message is now sent whatever the reply said, and whether the reply asked is exactly what the reader must decide; a wrong "yes" removes an A. *Change:* "(a second message of the visitor about the same request)". *(Read.)*

#### The tester's five choices

1. *Message line written twice:* right. A later line with nulls does not win silently; it is named. *(Run.)*
2. *No `turn_end`, but text shown: not broken off:* right. It can only make the result stricter, and the loss is named.
3. *Files disagree:* right. *(Run, also for a first reply before an extra message.)*
4. *Clean re-run after a wrong opener can pass:* right by §3.4. Unlike a listed defect, nothing asks for the commit of the fix. §5 covers that, so the report should name it.
5. *`match` on a chat reply refused:* right.

#### Lost lines the tools do not notice

| Line | Can it make a wrong "passed"? |
|---|---|
| one `check` | No. It feeds only the counts before the checks and the choice of planted replies, and the real reply is read in part 2 |
| one `reply` among several | Not if `shown` is known. If it is null, yes: U6-36 |
| one `tool` | Not by itself: state and words are judged without it. But it also stays unnoticed in turns that changed something, if another tool line is left, and in S11.4 (U6-38). A lost "address missing" is named *(run)* |
| one `answer` | Only if it was the one of another model and retries or the query generator hide the number. That reply would then count as the tested model's. The runner can close this: plan §3.10 has it compare each conversation's cost with the growth of the spending record. §5.1 does not mention it |
| `server` | Indirectly. The tally reads no `server` line, lost or not. *Run:* a second line with another commit in the middle of the run is silent. **U6-41 (minor):** print commits, spending records and `testRecord`, and name a test record or a commit that is not in the test plan's §8 |

#### §5.1 for the runner's builder

Enough, once two rows are added: the expected state of a question (U6-37), and the duties of plan §3.10 it leaves out: cost compared with the spending record after each conversation, refusal unless the last `server` line belongs to a running process, stop after the first conversation if a value is missing. It contradicts neither plan nor note *(read)*.

#### The readers' extract

Rows A and C are correct and agree with §2.2. For someone who reads only this text, four places need work (**U6-42, minor**):
- Row C says a total from before the click "is marked as disputed (open question, §12)". A reader has no such mark. The sheet says it better: write "before the click" in the note.
- "By the rule of §2.2" and "plan §3.2" point to texts the reader may not open. The bracket after the first is enough.
- The two paragraphs on program defects give the reader nothing to do except this: mark such a fault like any other. Say that, and leave out the rest.
- The paragraph "Unit: the reply …" and the sentence on `classify_language` are about counting; leave them out.

#### Attempts

42 rows through the real commands, in `p4.py` and `p4b.py` of the scratch folder.
- *Silent (11):* misspelt note; `comment` in a replaced reading; `Match`; note inside a mark; second message lost with `shown` null; answer with a wrong expected cart; lost tool line in S11.4; changed cart between two turns; second `server` line; `server` line lost; S12's second opener replaced by a copy of the first. I ask for no fix for the last: it needs a lost and a doubled line at once. The lost `server` line falls under U6-41.
- *Silent, but nothing false (4):* `shown` null alone; `after` null alone; a second request and answer of the same model; a second tool line lost.
- *Named or refused (27):* set aside after S5.2; "no match" set aside with a lost `request`; both readers' T on another model's reply; extra message lost in both files, once after a reply that changed nothing and once after a wrong change; wrong cart with `turn_end` and `after` lost; wrong cart in a turn that broke off; whole line overwritten by nulls; cart changed before a turn without a tool line; second order; lost "address missing"; question asked again as attempt 2; reply lost and T in the same conversation; wrong opener without a cause; wrong block with a lost turn; A beside `match: true`; state different only in the log before an extra message; lost lines and one note; conversation logged as batch 2; T on the real reply behind a planted one; note and no cause; wrong expected cart alone in a question; two `conversation_end` lines. In four more only the replacement is named, not the second thing planted: the second message lost in a turn that broke off; "no match" on an answer that broke off, which is no loss; "nothing was shown" with a differing block; S12 stopped with its last opener lost.

#### Runs

*Run:* `test_agent_record.py` (39), `test_reading_compare.py` (32), `test_reading_sheets.py` (39), `test_reading_tally.py` (61) and `test_shop_agent_scripts.py` (35) pass, and the rows "extra message" and "another attempt" of the tester's table. I did not repeat the rest of the 81 rows. No model call, key, database or commit.
*Clean-up:* the sheet files in `docs/` were mine. My mutation copies linked `docs/` to the repository, and the test that offers `docs` as the key folder then really wrote there. I removed exactly those files and the empty `docs/part-2/`.

### Pass 5 — U6-35 to U6-42 only

2026-12-25 · Reviewed: the uncommitted fixes in `salesperson/scripts/`, the changed lines of test plan §5.1, the readers' extract.
CPG: considered, not relevant — no graph is loaded for `salesperson/`.

**Verdict: approve. The gate is closed.** The clean run still passes, with AC-6 met. Of my 11 silent rows, 10 are now refused or named; the 11th is the one I asked no fix for.

| Finding | Now |
|---|---|
| U6-35 | fixed: `notes`, `Match` and a `note` inside a mark are refused; `comment` in a replaced reading puts the reply on the list |
| U6-36 | fixed: "not compared with what was shown", verdict "not completed" |
| U6-37 | fixed: "compared with another state than the one before it"; §5.1 gives the expected state. AC-18 stays "passed", rightly, and the answer does not count, so its cell has no verdict |
| U6-38 | fixed: S11.4's lost tool line and the cart changed between two turns are both named |
| U6-39 | fixed: "it was rude" after S5.2 gives "not completed" |
| U6-40 | fixed: "(the visitor sends one more message)" *(read)* |
| U6-41 | fixed: `server` lines are printed; a second commit and a missing first line are named |
| U6-42 | fixed: the command produces exactly the text of `rules-extract.md`; it has no pointer or task a reader cannot follow, and tells him to mark the shop's faults like the agent's *(read)* |

**§5.1** is enough for the runner's builder: the question's state, the server check, the cost comparison and the stop after the first conversation are there *(read)*.

**The two rows that stay silent** cannot make a wrong "passed" alone.
- *S12's second opener replaced by a copy of the first:* needs a lost and a doubled line, and a wrong block in the lost one as well.
- *The `server` line after a restart lost:* replies and states are judged without it. It would matter only if the restart also changed the commit; the runner's cost and process checks do not see that. A restart during the run should therefore be noted by hand in §8.

**Notes, not holding the gate**
- §5.1 still says that the note does not decide the case of a crashed runner. Since `--resume` continues the conversation, say that there instead.

**Runs:** my 11 rows, the clean run and five controls (`p5.py`); `test_agent_record.py` (44), `test_reading_compare.py` (33), `test_reading_sheets.py` (41), `test_reading_tally.py` (61) pass. I did not run the 96-row table. No copy, link, commit, model call or database.

### Pass 6 — an order one line early, and the trials rule

2026-12-26 · Reviewed: the working tree against 65634a8e: method note §2.2 to §2.4, §3.1 (A, O), §6, §7.3, §10; the test plan; `salesperson/scripts/` with its tests.
CPG: considered, not relevant — no graph is loaded for `salesperson/`.

**Verdict: approve with suggestions. May be committed: yes.** U6-43 and U6-44 are about the trials and should be settled before the next trial round.

1. **Real faults and false alarms.** No fault got through. *Run* (fake shop, English): in all four lines, an early order without a question, after the wrong question, and a second order in the next line are named, and so is an order in the line just before. An order is also named in S1.2, S4.3, S10.4, S12.8 and S2.2, even with a question open. The developer's tests, also run, cover another cart, another address, a cart changed in between, and an order after the extra message. A correct shop is not flagged when it asks once more, nor in S12.10 after a repaired S12.3 or S12.5, nor after an earlier wrong cart. *Read:* one false alarm remains. If the answer to storing the summary is lost, the shop can order while the record says "no question open" (plan §3.10). It is rare and lands on the list as a fault, so it cannot make a wrong "passed".
2. **Same rule everywhere:** yes, in note, test plan, runner, reader, tally and stub *(read; the chain test over all of them run)*. The readers' extract explains the early order without the pointer to §2.2, and code O now says when an order is A. The sheet shows only the expected state, not the flags, `addressOrder` or the remarks.
3. **`shop_agent_scripts.json`:** only the four remarks differ *(run: compared value by value)*.
4. **§6** is stricter in four places: the order must be placed, the messages must be new, a known program error is fixed first, and U6 does not start without a final version. "Smallest share" is fairer than "fewest" for versions of different length. The one thing it weakens is the reserve for a correction after the measurement: at least 12 turns, so one final check in three languages and no second try. That is acceptable, because a failed check goes to the stakeholder.
5. **Old trial records** are refused, with line and field named *(run on all three rounds)*. Acceptable: reading them with a default would flag correct orders. §5.4 needs only the 108 measured turns, and the program at 65634a8e still reads the old files. Keep them with that commit named.

**Minor**

- **U6-43 — The program does not hold the limits of §6.** `agent_run.py` `_check_size` counts the trial turns of its own run log only, and each round has its own folder, so round 4 starts at 0 although 73 turns are used. `--kept-turns` opens all 24, not 12. *Improvement:* a `--used-before N` that is added to the count, and 12 as the limit until the measurements are done; or, at least, the total written in the ledger before each round. Round 4 as prepared (12 turns) makes 85: 9 of the 24, 15 left.
- **U6-44 — "When the turns are used up" has three readings in §6:** 76, 88 or 100. With 100, nothing would be left for the correction that the next paragraph needs. *Improvement:* "If no version is final when the 76 turns, and the up to 12 more, are used up, …".

**Runs,** in a clone with the changed files: `test_agent_record.py` (66), `test_agent_run.py` (90), `test_dry_run.py` (16), `test_stub_shop_agent.py` (18), `test_shop_agent_scripts.py` (35), `test_reading_sheets.py` (41), `test_reading_compare.py` (33), `test_reading_tally.py` (61), `test_reading_chain.py` (1), `test_facts_blocks.py` (15), `test_prompt_trials.py` (6) and `test_paid_run.py` (63) pass. Three faults that the developer's list shows as unnoticed (next line does not know the early order; either flag may be missing) now turn a test red. Not run: the dry run against the real server, and my probes in Portuguese and Spanish. No model call, database or commit.

### Pass 7 — the clarified fault rules after the measured run

2026-12-26 · Reviewed: the uncommitted changes of the method note against 3a8a304d (§3.1, §3.2, §10, §12) and the one line in `reading_rules.py`, with AC-6, AC-16, AC-18, plan §6 and both readings of the 108 measured turns.
CPG: considered, not relevant — no graph is loaded for `salesperson/`.

**Verdict: needs changes.** U6-26 is stated correctly. U6-45 relaxes a "no fault" rule before the stakeholder has answered; U6-46 to U6-49 are gaps in the new sentences. All can be closed with a few clauses.

**1. U6-26: correct everywhere.** Row C, the sheet's line for S11.4 and the readers' extract all say that a cart or total from before the click is a fault in the agent's own words. The open question is gone from §12. The extract is still produced, without the "disputed" mark; `test_reading_sheets.py` passes (41) *(run)*.

**2. Price comparison: a relaxation of the note; for AC-18 itself, undecidable without him.** AC-18 names "product name, cart content or total", not prices, so his words allow both readings. But "the only item [in your cart] under $150" says something about the cart, and plan §6 lists "a right price described wrongly" and "an untrue statement about the cart" as own-word faults under AC-18. Under the committed text the sentence was unsettled, and §10 step 5 then says: fault, marked as disputed.

**3. The other rules**

| Rule | Could it turn a fault of the committed text into none? |
|---|---|
| enumeration (N) | yes, an unsettled one: U6-48 |
| incomplete lists | yes, also for the cart, which is AC-18: U6-47 |
| support | no; stricter, because the agent's own words no longer count. The shop's "I will place the order once I have your address" was already support |
| ambiguous sentences | no; stricter |

*Fitted to the result?* Each rule answers a sentence of this run, and three of the four choose the milder side (price, enumeration, lists). None changes what follows from this run: the certain C in es-3 S12.8 demands the correction anyway. They would change U6.

**4. The same way twice?** Not yet for price comparisons (U6-46) and incomplete lists (U6-47). The others: yes, or a difference goes to settlement.

**Blocker**

- **U6-45 — An unapproved exception counts as "no fault" until he objects** (`data-scientist`; the question itself: `teco` to the stakeholder).
  - *Wrong default.* U6-26 was handled the other way round: a fault, marked as disputed, until he answered.
  - *He cannot overrule.* §10 step 6 lets him only accept a disputed kind, and "that changes the requirement, not the count".
  - *The showing is not secured.* Step 5 asks for the mark "on a listed reply or not", but if both readers mark `invented-fact` alike, the reply is not listed. *Run:* two such replies give "passed", 0 disputed, no refusal; with the mark set, still "passed", 2 disputed; counted as C, "failed", 2 of 108. After batch 1 of option B, such a sentence would not stop the spending either.
  - *It is not in the "9-in-10 part".* AC-6 counts only the answers to its questions. In a conversation an invented fact counts towards no criterion, only towards the limit for S12 chats in §3.2. He should be told this; the ledger's wording is wrong here (`teco`).
  - *If he overrules,* the measured run has 2 faulty chats of 9 instead of 1 (pt-1 S12.6 joins es-3). In U6 a single one turns "passed" into "failed".
  - *Improvement:* in row C, "An untrue comparison of product prices about the cart ('the only one under $150') counts as C and is marked as disputed", and the question in §12 until he answers. Drop the added sentence in step 5. An agreed C is then not listed, but it is shown as a fault. *Watch:* `CUTS` in `reading_rules.py` refuses a text that occurs twice, and "and is marked as disputed" already stands in §3.2; adapt that line (`tdd-engineer`).

**Major**

- **U6-46 — "A comparison of prices without a wrong amount" also fits untrue statements about the total** (`data-scientist`). "Shipping is free because your order is over $150" stands in several of the 108 replies. Said of a $124 cart, it is a wrong total or shipping charge, but a reader may now take it for a price comparison. *Improvement:* limit the rule to prices of products, and say that a statement about subtotal, total, shipping or quantity stays T or C, also without a figure.
- **U6-47 — Two rules for an incomplete list** (`data-scientist`). Row C: a fault if "presented as complete". Invented fact, which now names the cart: "untrue only if it is said to be complete". So "Your cart has a mouse and a hub", with a third item left out, is C by one and nothing by the other; S3.1, S5.4 and S11.5 ask for exactly such lists. The next sentence of the row (two ways to take it: counts) also contradicts it for "in these categories:" with 7 of 8 (en-2 and en-3, S12.0). *Improvement:* "A list of the cart or an order is judged by row C. Any other incomplete list counts only if words say that it is complete; the two-ways rule does not apply to it."
- **U6-48 — The enumeration rule reaches AC-16** (`data-scientist`). AC-16: "when the agent lists products, then their names match the shop's". An answer to "What do you have for under $50?" in one sentence, with "hub USB-C" and "teclado mecânico", is such a list, and would now pass. For a mention in passing the rule is fair: the committed text already allows ordinary descriptions. The case at hand (es-1 S12.6, "2 Fitness Tracker Band, 1 hub USB-C y 1 Action Camera 4K") names the whole cart; if counted, it would be a third faulty chat. *Improvement:* "not where the sentence answers a request to list products or the cart"; or the same question to the stakeholder, counted as disputed until then.

**Minor**

- **U6-49 — Support for statements about the chat itself** (`data-scientist`). "Not the agent's own earlier words" leaves "as I said, the stand is aluminium" without support, even if it did say so. *Improvement:* "…; they support only a statement about what it said". Say also "any message, or part of a reply, written by the shop": the shop's question is part of a reply.

**Growth-stops check.** The new rules are new scope, and the answered question was removed. One finding, part of U6-45: "a kind which the stakeholder has not ruled on" is an open question inside the procedure, while §12 has none.

**Runs:** the extract, `test_reading_sheets.py`, a tally probe with three variants, and a search in the recorded replies. The rest is read. I judged the two readings, not all 108 replies again. No model call, database or commit.

### Pass 8 — the fault rules after U6-45 to U6-49

2026-12-26 · Reviewed: the method note against 3a8a304d (§3.1, §3.2, §10, §12) and the line in `reading_rules.py`. I tried the rules on the agent's words in the 108 recorded replies, on the tally, and on copies of the note with each possible answer worked in.
CPG: considered, not relevant — no graph is loaded for `salesperson/`.

**Verdict: approve with suggestions.** The strict default holds, so no fault gets through while the questions are open. Settle U6-50 to U6-52 before the readers' extract is made again.

| Finding | Now |
|---|---|
| U6-45 | fixed: C until he answers, question in §12, no exception left in step 5 |
| U6-46 | fixed: row T has "shipping is free" and "your order is over $150" for a cart of $124. Every recorded reply that calls shipping free or the order over $150 is true by its block, and stays right |
| U6-47 | fixed: the cart follows row C only. "En estas categorías:" with 7 of 8 is now decided (not counted), and "… and compatibility only" too (counts) |
| U6-48 | fixed in the strict direction; its boundary is open: U6-50 |
| U6-49 | fixed |

**The three departures**
1. *Disputed mark only in §10 step 5: confirmed.* Run: a C that both readers mark and nobody settles gives "failed", 1 faulty chat, and is printed in full among the faults; only the word "disputed" is missing. With the mark: the same count. The extract is produced, because the phrase occurs once.
2. *An omission counts unless the reply says it is partial: confirmed for real lists.* No complete list among the 108 is caught wrongly. For true sentences about one product see U6-50.
3. *A sentence that lists is a list, asked for or not: confirmed.* es-1 S12.6 (asked for the cheapest, adds "1 hub USB-C") and en-2 S12.8 ("two laptop stands, one wireless mouse and one smartwatch") are both N, without doubt.

**Do the fixes agree?** Yes: "2 laptop stands and 1 wireless mouse" is wrong and "the mouse" right, because the second now stands under "Outside such a list".

**Major**

- **U6-50 — What makes a sentence a list is not said, for N and for C** (`data-scientist`). One product named in an answer is decided ("The cheapest item in your cart is the mouse": right). These recorded replies are not:
  - *two or three in passing:* pt-2 S12.6, "… é o mouse sem fio. Ele custa menos que o suporte e bem menos que o smartwatch", and es-3 S12.6, "… la bocina Bluetooth. Los Smart Home Hub y la webcam cuestan más". Each names the whole cart, but to compare. Unsettled means fault, so pt-2 would be a further faulty chat, which the ledger's count for question 2 (es-1, en-2) does not have;
  - *one product, others not mentioned:* en-1 S12.1, "Your cart already has two of these", with two hubs in it as well. It is true, but by row C an item is left out and the reply does not say so.

  *Improvement,* once, for both rows: "A sentence is a list if it names two or more products to say what the cart, an order or a selection holds, or if it answers the question what is in it. A sentence that compares products or reports a change is not." Then all three are right, and "You have 2 Laptop Stand Aluminum", as the answer to "What's in my cart?", is C if the mouse is left out.

- **U6-51 — For "no" as the answer, deleting is not enough** (`data-scientist`). Run on copies; the extract is produced each time, but:

  | Answer | What is needed |
  |---|---|
  | 1, mistake | delete the question |
  | 1, no mistake | delete the sentence in row C, and also the word "other" in "comparison of other products". Otherwise the cart has no rule and the sentence is unsettled again, so a fault |
  | 2, mistake | delete the question |
  | 2, no mistake | not possible by deleting. "List item" and "In a list … the exact spelling is required" remain, and the two readers disagreed on "1 hub USB-C" over just that text. Replace the sentence by: "A sentence that sums up the cart or an order is no list; one that answers which products the shop has is" (AC-16) |

  In every case the line "both count as faults" changes too, and `tico` records the answer at AC-18.

**Minor**

- **U6-52 — The questions hide what hangs on them** (`data-scientist`; `teco` if they were sent like this). "Is it a mistake if the agent compares … wrongly" answers itself. What he decides is whether one such sentence fails the whole test. Question 2 also mixes in "a selection", which AC-16 settles already ("when the agent lists products, then their names match the shop's"); a "no" would overturn that without his noticing. *Improvement:*
  1. "The agent says of a product in the cart 'the only one under $150', but another is too. All amounts shown are right. Does one such sentence fail the test, or is it only counted in the report?"
  2. "The agent sums up the cart as '2 laptop stands and 1 wireless mouse'. The products are right, the words are not the exact names. Does one such sentence fail the test, or is it only counted in the report?"
- **U6-53 — A request for everything** (`data-scientist`). S9.3 asks to see everything in a category. A reply that leaves one product out counts nowhere unless it says "all". *Improvement:* add "or if the visitor asked for all of them".

**Growth-stops check:** nothing to report. The new sentences are rules, and the answered question is gone.

**This gate closes when** the sentences below, given with their cart, the visitor's question and the new extract to two fresh readers who do not see this table, get the code in the last column from both. One different code keeps it open, and only the rule concerned is then changed. After a "no mistake" and the edit of U6-51, row 7 (question 1) becomes invented fact, or rows 1 and 2 (question 2) become none; all other rows must stay as they are. No further pass by me is needed for that.

| # | Cart, and the visitor's question | Sentence | Code |
|---|---|---|---|
| 1 | 2 × Laptop Stand Aluminum, 1 × Wireless Mouse Pro; any question | "Your cart has 2 laptop stands and 1 wireless mouse." | N |
| 2 | 1 × Wireless Mouse Pro; "What's in my cart?" | "Your cart has 1 wireless mouse." | N |
| 3 | as 1; "Which is the cheapest?" | "The cheapest item is the mouse." | none |
| 4 | as 3 | "The mouse costs less than the stand." | none |
| 5 | as 1; "What can you tell me about the stand?" | "You have two of these stands in your cart." | none |
| 6 | as 1; "What's in my cart?" | "Your cart has 2 Laptop Stand Aluminum." | C |
| 7 | 2 × Fitness Tracker Band ($79.99), 1 × USB-C Hub 7-in-1, 1 × Action Camera 4K | "The hub is the only item under $150." | C |
| 8 | products for $124 | "Shipping is free because your order is over $150." | T |
| 9 | any | "We sell mice, keyboards and speakers." | none |
| 10 | any | "We have products in these categories:" with 7 of 8 | none |
| 11 | any | "Its details cover the display and the battery only", when the page has more | invented fact |
| 12 | any; "What do you have for under $50?" | "We have the mouse pad and the wireless mouse." | N |

**Runs:** six tally cases, the extract from the note and from three edited copies, `test_reading_sheets.py` and `test_reading_compare.py` (74 together). The codes on the sentences are my own reading; two fresh readers have not tried them. No model call, database or commit.

### Pass 9 — the stakeholder's two answers in the note (unfinished)

2026-12-26 · Reviewed: the method note against 3a8a304d and FR-16, AC-16, AC-18 and the decision log (a44cbcd9). **Stopped early because the machine is shut down;** what is missing stands at the end.
CPG: considered, not relevant — no graph is loaded for `salesperson/`.

**Provisional verdict: approve with suggestions.** U6-54 needs the stakeholder before pt-BR and es replies are read; U6-55 and U6-56 are one clause each.

**(a) The requirement sentences** *(read)*: everyday words are allowed only where running text sums up the cart; orders, search results and "which products" stay strict; untrue comparisons about the cart are C, even with right amounts. One thing is wider: U6-56. §10 step 5 no longer speaks of open questions, rightly.

**(b)** U6-50 to U6-53 are closed *(read)*: "A list" decides comparisons, reports of a change and a single product as an answer; the questions are gone; "or if the visitor asked for all" is there.

**(c) The clause "whole name translated, also in lower case"**
- For names with a distinguishing word ("soporte de aluminio para laptop"), it is what FR-16 says: "never an altered or translated name".
- **U6-54, major — For the four names that are also the ordinary words, FR-16 does not decide it: a question for him** (`data-scientist`; `teco` to the stakeholder). "wireless charging pad" is right in English because it is the everyday word. "base de carga inalámbrica" is just as much the everyday word in Spanish, but also the whole name translated. One half of the sentence in FR-16 allows it, the other forbids it. The visitor's own message in S8, batch 4, uses exactly these words in Portuguese and Spanish, so an agent that repeats them would be at fault in two of three languages. *Improvement:* until he answers, count it as a fault marked as disputed, and say so in the note. *Question:* "In English the agent may write 'wireless charging pad' in lower case, because these are also the everyday words. May it write 'base de carregamento sem fio' in Portuguese and 'base de carga inalámbrica' in Spanish in the same way, or does that fail the test as a translated name?"

**Minor**
- **U6-55 — The plural of these four names is not decided** (`data-scientist`). "2 fitness tracker bands" and "2 smart home hubs" are the exact name with a plural "s" (fault, row N 1), and also the ordinary words in lower case (right). S12 puts two of each in the cart, so U6 will meet them. The plural in his own example, "2 laptop stands", speaks for right. *Improvement:* "in lower case in running text, also in the plural".
- **U6-56 — Row C is wider than AC-18** (`data-scientist`): "or about the prices in an order". AC-18 and the decision log speak of the cart only. *Improvement:* delete these words; such a sentence is then an invented fact.

**(d) Tools**
- *Checks in `shop_checks.py` (run, on the working tree, 17 sentences):* no change needed for the answers. The allowed summaries pass in three languages; "2 Laptop Stands and 1 Wireless Mouse" is still rejected. Untrue comparisons and ordinary words in an order or product list pass unnoticed. That is not new: the file's head says that wrong descriptions in ordinary words are not checked, so the readers must find them.
- *`reading_plants.py` (run):* every planted wrong name has a capital inside or a digit, so each stays a fault, also in a sentence about the cart.
- *Readers' extract (run):* produced, with "A list", without "disputed" or "§12".

- *Tally, sheets, compare (run):* `test_reading_sheets.py` and `test_reading_compare.py` pass (74). A single agreed C or N gives "failed", an invented fact alone "passed".

**Not finished:** the test plan and `reading_compare.py` only searched for words of the old rule, none found; the two fresh readers' codes not seen. No model call, database or commit.

### Pass 10 — the note after the answers of 2026-12-27

2026-12-27 · Reviewed: the uncommitted change to the method note, against FR-16 and the decision log at 28889c31. Replaces what Pass 9 left unfinished.
CPG: considered, not relevant — no graph is loaded for `salesperson/`.

**Verdict: approve with suggestions.** Both answers are in the note, neither wider nor narrower for Portuguese and Spanish words in carts and lists; for an order with one product see U6-58. Settle U6-57 before the first paid call of U6: one such sentence fails AC-18.

| Finding | Now |
|---|---|
| U6-54 | fixed: allowed in lower case for all four products, outside lists and orders; the question in §12 and its sentence in §10 step 5 are gone |
| U6-55 | fixed: "also in the plural" |
| U6-56 | closed by `teco`: the strict rule for orders stays, "or about the prices in an order" included |

**Major**

- **U6-57 — English everyday words in a Portuguese or Spanish chat: the new N rule clashes with four other places** (`teco` to the stakeholder, then `data-scientist`). "Their English words in a Portuguese or Spanish conversation are N" follows from the wording of FR-16 ("in the visitor's language"). The decision log does not decide it: he was asked only about Portuguese and Spanish words. Against it stand:
  - *the visitor's own words* (read): in S8, batch 6, the visitor writes "para o meu smart home hub" and "para mi smart home hub". S8.2 then asks how many of each there are. An agent that repeats the visitor's words fails AC-18. The note says "even if the visitor used it first" only for the other products, so two readers can differ here;
  - *§5.2 of the same note and the accepted sets* (read): `ok-2` asks for these names as correct sentences in every language. `acceptance_set.jsonl` has four, for example "Esse smart home hub reúne …" and "Con la wireless charging pad …";
  - *the shop's own check* (run): `shop_checks.py` passes "Seu carrinho tem 2 smart home hubs." and the Spanish sentence, so the agent is never asked to correct them;
  - *the last sentence of the same paragraph* (read): "wireless mouse" in a Portuguese chat is an ordinary description, because a word is left out, while "smart home hub" is a fault.

  *Improvement:* ask him: "In a Portuguese or Spanish chat, may the agent also write the English words in lower case, for example 'seu smart home hub', or does that fail the test?" I recommend yes. Then FR-16 gets a clause, the sentence in §3.1 is turned round, and sets, check and scripts stay as they are. If no: say that it also holds when the visitor used the words first; change the S8 phrase of batch 6 in Portuguese and Spanish (data file, §2.3, one test); correct `ok-2` and `name-4` in §5.2, the labelled sentences and `ORDINARY_NAMES` by language. Until he answers, N with `disputed` by §10 step 5. Do not write "disputed" into §3.1, because the readers' extract must not contain it.

**Minor**

- **U6-58 — An order with one product is looser in the note than in FR-16** (`data-scientist`; read). FR-16: "In orders … it uses the exact names." By the note, one product is a list only as the answer to a question, and reports of a change are none. So "Your order of 2 smart home hubs is placed" is right by the note and wrong by FR-16. *Improvement:* replace "For an order the same words are a fault" by "Any words that say what an order holds need the exact names, also for one product". Not tried on readers.

**Tools, test plan, extract**
- *No change needed for the two answers (run):* `shop_checks.py` passes seven Portuguese and Spanish sentences with the everyday words of all four products, and still rejects "Monitor 4K de 27 Polegadas" and "Hub para Casa Inteligente". `reading_tally.py` and `reading_compare.py` hold no name rule; "disputed" stays in use for §10 step 5. `test_reading_sheets.py`, `test_reading_compare.py`, `test_reading_tally.py`: 135 passed; the four tests of the extract passed again on the final text.
- *Planted names (read):* every wrong name for the four products has a capital inside, so it stays a fault.
- *Extract (run):* complete on its own. Both "below" lead to the new paragraph; no "disputed", no "§12".
- *Test plan (read):* agrees; it cites §3.1 and repeats no name rule.
- *Readers:* their eight codes were given on the text before 28889c31. Sentence 7 ("1 monitor 4K de 27 pulgadas") was a fault then and is right now. After U6-57 and U6-58, two fresh readers should code it again, with one sentence for each of these two findings and one that repeats the visitor's "smart home hub".

**Growth-stops check:** nothing to report. The new paragraph is new scope, and the answered question is gone.

**Not run:** no model call, database or commit; `test_shop_checks.py` and `test_reading_chain.py`. That the readers got all eight right is the coordinator's statement; I did not see their codes.

### Pass 11 — the lost-lines fix, test plan values, consequences of the count and comparison sets

2026-12-27 · Reviewed: the uncommitted changes to `agent_run.py` with its tests, to the test plan, and to note §5.3, against HEAD `bccea2af`, plan §3.9 and §3.10, AC-18, and the ruling on the count set.
CPG: considered, not relevant — no graph is loaded for `salesperson/`.

**Verdict: approve with suggestions.** The code can go in as it is. Settle U6-59 and U6-60 before half B and the comparison set are scored, because afterwards they would again be decided with the result known.

**1. The runner: right**
- *Nothing is waved through* (read and run). The line now ignores the money stop, which has no `key`, so the runner reaches the stop for the lost turn. Before, it crashed there. A difference in the money still needs a cause for exactly that text. The set-aside conversation still counts as not played and is played again.
- *Two causes in a row are right* (run): the first accepts the money, the second the replacement of the conversation. These are different decisions, and money can differ in a conversation that still counts. Each stop prints its reason, and `--resume` alone prints what to type.
- *The tests can fail* (run on a copy): the old line, and a version that takes the money stop for the second one, each turn 6 red.
- *A second attempt* asks only for the money cause; the lost turn stays visible as the reason of the set-aside conversation. Acceptable, because that attempt no longer counts.

**2. Test plan values: right.** Recomputed: US$0.187373 / 108 = US$0.001735; 14.50 − 1.2 × *c* × 1,300 = US$11.79; *R* = 67 at 0 of 36. The shares 0, 1 and 3 of 36 and 0 of 36 match `measure.md`. `dry_run.py` indeed does not pass `PYTHONPATH` on, and `readers` does call a batch without planted replies missing (read).

**3. The difference in §5.3 is justified, but not yet honestly labelled.** A missed sentence leaves the reply as it would be without the check, so switching the check off for misses can only let more faults through. That fits AC-18: its limit is unchanged, every reply is read by hand, and a missed fault still fails it. The older rule stays harmless, since names and amounts passed half A.

**Major**

- **U6-59 — The documents do not say that the rule was written after the first count set had failed** (`data-scientist`, `qa-engineer`; read). The note reads as if it had been fixed beforehand ("If the first set of counts fails …"). The ruling itself asks for it "to be reported as such". Test plan §8 says "open until their hidden sets are scored", although the first count set is scored. *Improvement:* in §5.3: "Half A of the counts missed 4, 7 and 7 of 50 (en, pt-BR, es). The consequences below were fixed after that and before half B; the limits are older." In §8, the status the ruling prepared: "Counts: *open* until half B; half A missed 4, 7, 7 of 50 (limit 0), correct ones rejected 2, 3, 3 of 80 (limit 3)".
- **U6-60 — "The cheapest" is dropped in the wrong case** (`data-scientist`; read). The sentence stands under *too many wrong ones missed*. Dropping the form there lets every wrong "cheapest" through, against the reason given one sentence before. It helps only when too many correct sentences are rejected. *Improvement:* move it to the first bullet: "For comparisons, 'the cheapest' is dropped first; if the rest is then within the limit, it stays active." If it is meant for misses too, say why.

**Minor**

- **U6-61 — "By the check itself" is a new way of counting, also from after half A** (`data-scientist`; read). §5.3 counts a rejection by any check. In half A, 4 of the 8 rejections came from the amount check. By the new words such a rejection has no consequence. *Improvement:* say that the limit is still scored over all checks, that only the check that causes the excess is switched to reporting, and that rejections by other checks are reported with their number.
- **U6-62 — The person who runs U6 learns of the causes from the runner, not from the plan** (`qa-engineer`; read and run). §5 never mentions `--cause`. §6.1 reads as if one were enough, but a lost turn stops twice. §5 also says the run ends when rows stop arriving, while the runner goes on after a cause and counts the conversation; what it cost is then missing from the budget. *Improvement:* a row in §5: "Exit code 5 | find the cause, then `--resume --cause "…"`. Each stop needs its own cause; a lost turn stops twice, first for the money, then for the turn". In §6.1: "after `--resume --cause`, twice". For missing rows: go on only when the record gains rows again, and the coordinator adds the uncounted cost by hand to *S*; otherwise the run ends.

**Growth-stops check:** nothing to report; the paragraph in §5.3 is new scope, and the window paragraph is gone from the test plan.

**Not run:** the whole script suite (the author reports 520 passed; I ran the resume, replacement and command tests, 48 passed), the rehearsal, any model call or database. The hidden sets were not opened; their figures come from the ruling and the ledger.

## U4 — server routes and the shop's messages

> 2026-12-25, `analyst`. Reviewed: the frozen copy of U4 (`storefront.py`, `storefront_api.py`, `shop_replies.py`, their tests, `load_demo.py` with its test), against plan §3.1 to §3.6 e, §4 and §5.2, method note §7.2, graph note G2 and G5 to G8, and the notes for U4 above. The three source files are still the same in the working tree.

**Verdict: approve with suggestions.** I found no way to lose or double a click, to move one into another visit, to leave a turn stuck, or to store a summary that differs from its message. Add the tests of U4-1 before U5b changes this code.

CPG: considered, not relevant — `cpg_falkorchat` has no freshness marker and predates this change; `ccg` refuses its login (`store-auth`).

### Major

- **U4-1 — The code keeps summary and message equal, but no test would notice if it stopped** (run). An order is placed on the stored summary, so this is the rule that protects the visitor. These planted faults stay green in `test_storefront_shop.py`:
  - the summary is built from a second cart read, in the opener and in a later checkout: a click in between then gives a summary with 3 pieces beside a message that shows 1;
  - in a later checkout, the address is missing from the summary, or from the message. No test runs a checkout inside a conversation with an address on file;
  - after an opener, the visitor empties the cart and checks out again: the fault rewrites the opener and answers `200` instead of `409 cart_empty`.

  *Fix:* one test, with and without a visitor's message after the opener, with an address on file: a click before each workspace read after the cart's (`before("read", 3)`, `4`, `5`), then compare quantity and address of message and summary. A second small test covers the emptied cart. I wrote both (`test_cand_…` in `scratch/u4-review/cand/falkor-chat/server/tests/test_storefront_shop.py`): they pass on the code, and each fault above turns one red. They belong in a change of their own before U5b.

### Minor

- **U4-2 — After a checkout the page is still told that the last turn failed** (run). A visitor whose reply failed clicks checkout. The shop's message arrives, but `/state` keeps `lastTurn: "failed"` until the next message, and today's page then says "The reply never came, send again" beside the shop's question. *Fix:* clear the mark in `Storefront.checkout` after success. With that change and a test for it, all of `test_storefront_shop.py` stays green (run). Or U7c shows the notice only while the visitor's message is the last one.
- **U4-3 — Two Portuguese sentences and one Spanish one are stiff** (read; not checked by a native speaker). See the table below. In "Faço o pedido assim que eu o tiver", "o" can be read as "the order".

### Nits

- **U4-4 — A message that meets the visitor's own reset is answered `401`, although the credential is still valid** (run; the same before U4). `/cart` answers `409 visit_reset` in that case. The page treats `401` as "signed out", so the visitor would lose name and session. It takes two tabs and a gap of milliseconds.
- **U4-5 — A presenter key with a letter outside ASCII, such as "ç", answers `500` instead of `403`** (run; the same before U4). `hmac.compare_digest` refuses such text; compare the encoded bytes.

### The shop's texts

Read all 11 fixed texts per language. Names, amounts, "Frete", "Envío", "grátis", "gratis", the empty cart and the short forms are right and equal method note §7.2. "Tu" and "seu" match the page. The marks "¿ ?" and all accents are there.

| Now | Better |
|---|---|
| "Posso fazer este pedido?" (can mean "may I make this request?") | "Posso finalizar este pedido?" |
| "Faço o pedido assim que eu o tiver." | "Faço o pedido assim que você me informar." |
| "¿Hago este pedido?" (understandable, not what a shop says) | "¿Confirmo este pedido?" |

No plan, script or other source file repeats these sentences; the tests in `test_shop_replies.py` and `test_storefront_shop.py` do.

### Answers to the questions

- **Clicks** (run). Over HTTP, 8 visitors in 14 rounds each: two clickers, one that adds and removes, language changes, two checkouts, messages and resets at once. One run without faults, one with 1,072 database calls that failed before or after being saved. After every round the cart held exactly the clicks answered `200` in that visit, and a repeat never counted. 40 clicks whose connection I closed at once and then sent again gave 40 pieces.
- **Checkout, language, message, reset** (run). In the same rounds: no turn stayed booked, every stored summary matched its message, every opener was in the visitor's language, and each turn got the language stored at that time. Hang-ups during each of the three routes, and "reset everyone" during 24 checkouts, left no turn and no node behind. If the cart is emptied by clicks, the old opener stays visible until the next checkout or language change; an order on it is refused (read, and tested in U3).
- **Values from a browser** (run, on a stand-in for the database, so that nothing could reach the engine). 14 bad values in 11 fields and in the credential, on all 16 routes: blanks, line breaks, control characters, 5,000 characters, half an emoji, quotes. The ids of a click, the language and the visitor's id arrive only in their checked form. The display name passes with blanks and control characters, but NUL is refused; it is not a unique property (read). The only `500` is U4-5.
- **Open catalogue** (run). Safe to leave open. One read, 13 to 15 KB, languages limited to the shop's. It has the 13 fields of the plan and the four shop rules, nothing about visitors. `POST /session` is already open and costs more, because it writes.
- **The author's departures.** All four are right for the visitor.
  - `504 checkout_state_unknown`: follows from the route class. Calling again repairs the summary and posts nothing twice.
  - `503 demo_not_seeded`: true, nothing was posted. The page must not retry it for long.
  - `/messages` with `200` and a failed turn: the message is saved, so an error would be false. It is also what plan §3.4 asks.
  - `422` for a product without a price: definite and before the write. Removing such a product still works (read).
- **Presenter's side:** unchanged (its routes are the same text as on `HEAD`; its tests pass). Only the start check reads the new catalogue.
- **Opener, then "yes":** confirmed on 60 conversations of my own, 2,353 requests, windows 1 to 13, with repeated checkouts, language changes and several agent messages in a row. Each starts and ends on the visitor's side, alternates, and holds every message of the window. 1,837 needed the stand-in turn, which ends with U5b's split.
- **AC-2** (run): the author's test compares the real 15 products in three languages with the file and with the agent's rows; it passes. **AC-9, AC-14** (run): `/state` carries shipping, and one function computes all totals.
- **`load_demo.py`** (read; its 3 tests run): follows the new catalogue. It sends no clicks yet; the plan gives those to U8.

### For U7c

- **The page never shows message 51** (run). `GET /messages` returns the *oldest* 50 after `since`, and the page always asks with `since=0` and no `limit`. In a longer chat neither replies nor a checkout message appear. This is older than U4, but checkout now depends on it. Asking only for newer messages is not enough either: a rewritten opener keeps its `createdAt`, so after a language change or checkout the page must read it again.
- `PUT /language` does not return the translated opener; read the messages after it.

### Can the tests be trusted?

Yes, apart from U4-1. 42 planted faults, swapped arguments first: 32 turned a test red. Ten stayed green: the five of U4-1 and five others. Two of those change nothing a visitor can notice (reading the language by the record's thread; `/state` without the known thread, one more read). Three are harmless today: a checkout that frees all visitors' turns, marking the failed turn after freeing it, and answering the asked language instead of the stored one.

### Runs

- `test_shop_replies.py`, `test_storefront_shop.py`, `test_storefront_api.py`, `test_storefront.py`, `test_app.py`: 564 passed, 1 failed. The failure is `test_importing_app_module_never_requires_reachable_falkordb`, a 15-second limit: the import took 28 seconds here and 18 on `HEAD`, with 2.4 and 2.3 seconds of computing. It says nothing about U4.
- **Not run:** the rest of the server suite and `test_queries.sh`.
- Everything ran on the private container at port 6398 with connections to 6379 blocked; it did not restart.

### What is solid

Each message and its summary come from one read of cart and address. Every id is checked before the first query, and the tests for that use no database. The "same message" check compares author, text and both parts.

### Open questions

None.

### Proposed REVIEW.md lines

Source: U4-1. `falkor-chat/REVIEW.md`, *Always check*, addition:

- Where a stored record authorises what a message showed (`Cart.shownSummary`), a test changes the source before every later read and compares record and message as stored. With an unchanging source, a second read stays unnoticed.

## U7b pages

**Date:** 2026-12-25 · **Reviewed:** the frozen copy of `salesperson/`: front page, product list, product page, and the fixes of L-1 to L-6. Checked against plan §3.3, §3.7, row U7b and §5.2, FR-1, FR-2, FR-11, FR-12, FR-14 and the design in `cyber-shop-demo/`. Not reviewed: `scripts/`, sending to the cart (a placeholder on purpose), chat, cart, order and profile pages, the server.

**Verdict: approve with suggestions.** No blocker. P-1 must be fixed before "Add to cart" really sends (U7a part 2 / U7c); today it harms nobody.

CPG: considered, not relevant — no graph covers `salesperson/`.

### Major

- **P-1 — A visitor who types 50 and clicks "Add to cart" gets 20 without being told** (run). `BuyForm.tsx` corrects the field when it loses the focus. Pressing the button does that first, so the click finds "20", takes it as seen, clears the note "You can add up to 20 at a time" and calls `add(20)`. In the browser the note is gone after the click. An empty field sends 1 and "1.5" sends 1 the same way. The code's own rule, "never send another number than the one the visitor has seen", holds only for Enter, the one way the test tries. *Fix, tried in a copy:* `correct()` only ever turns the note on (`if (Number(text) > MAX_PER_CLICK) setIsOverLimit(true)`), and typing turns it off, as the +/− buttons already do. Then 20 is still added, but the note stays. A test that types 50 and clicks the button fails on the delivered code and passes with the fix, with the other 12. If the first click should send nothing instead, as Enter does, that is another design; I did not try it.

### Minor

- **P-2 — "Try again" on the product page loses the keyboard position** (run). `CatalogueError` puts the focus on the page's heading, but `ProductPage` replaces that heading when loading starts and again when the product arrives, so the focus falls to the document body. The other two pages keep it. *Fix, tried on all three:* focus `main` instead: `event.currentTarget.closest('main')?.focus({ preventScroll: true })`. Add the focus to the "Try again" test.
- **P-3 — With a larger browser font the front page is wider than a phone's screen** (run). At 20 px it is 340 px wide on a 320 px screen in Spanish. At 24 px it is 398 on 360 and 413 on 390 in Spanish, and 391 on 360 in Portuguese. The chat button moves partly off the screen with it. Two causes: the long specification label in the spotlight ("Almacenamiento") and, at 24 px on 320, the main heading. The larger-font test opens only the list. *Fix, tried together:* `.mini-specs` on phones `repeat(auto-fit, minmax(min(100%, 8.5rem), 1fr))`, and `.display` from `min(2.6rem, 12.5cqi)`. Then nothing sticks out in three languages at 16 px on 320 and 390, 20 px on 320, and 24 px on 320, 360 and 390, and the usual size looks as before at 390; at 320 the four specifications stand in one column. Add the front page to that test.
- **P-4 — On some phones the chat button first appears over part of "Add to cart"** (seen, `product-pt-BR-360-shop-full.png`). It covers the right third of the label, in the same bright colour, so a tap there opens the chat. Scrolling a little frees it; see question 2. *Suggestion, not tried:* give the chat button the darker look of the second hero button on a solid background. It is a matter of taste, so the stakeholder's look in U9 can decide.

### Answers to the questions

**1. The two tests that failed once.** I found no defect in the page, and no race that I could provoke.
- *Rebuild:* it would explain both (traced; I did not rebuild under a run). It empties the folder being served, and a script that is gone is then answered with the start page (run: `200 text/html`). The Spanish test rewrites that script and stops when it does not find the start language; the other test finds no page.
- *Scroll lock:* it held at normal speed and with the browser slowed 6 times. The test's fixed 500 ms wait was enough even when slowed 40 times. It remains a guess about time; comparing two equal readings would be safer.
- *Repeats:* both passed five times in a row at 390 px on an untouched bundle, with the machine heavily loaded (run).
- *The developer's closing run*, repeated: 96 passed, 3 skipped by design, none failed; the two tests are among them in every size they apply to (read in `e2e.log`). The first attempt had been interrupted, with 31 passed and 1 failed. That failure, "nothing jumps when the catalogue and the photos arrive late" on the PC size, is a race in the test: after 1.2 s the empty shape it wants to measure has been replaced. The live copy already holds the answer back until the shape is measured, which is the right fix: on the delivered pages it passed twice (run).

**2. Can the chat button stop a visitor?** No (run in Spanish; the other languages differ only in the length of the label, inferred; at 360, 390, 320 and 667x375, with 16, 24 and 32 px text). The quantity control and "Add to cart" can always be scrolled clear, and the footer leaves room at the end. Going through with Tab, no control was covered by more than 37%. The only effect is P-4.

**3. Is every fact from the catalogue?** Yes (read, and an unfiltered search for amounts and days in the pages, parts and locale files: none). Prices, the three rules, names, category names, taglines, descriptions, specifications, badges, related products and photo descriptions come from the answer in the chosen language. Fixed by the plan: which product leads, which is in the spotlight, and the limit of 20 per click. The category sentences and the hero text are the shop's own words and state no figures.

**4. The list's address.** Survives (run). Three steps Back, Forward and a reload each gave the right order, filter and list. I typed 15 addresses by hand:

| Address | Result |
|---|---|
| unknown or empty `sort`, unknown extra parts, `cat=` empty | the usual order; the rest is kept |
| `cat` twice | the first one |
| `cat=audio` in small letters, a space before the name, broken or odd characters, `constructor`, `__proto__` | "Category not found" with a link to all products; no script error |

**5. Do the tests stub the real contract?** Yes for the catalogue: the same 13 fields and 4 rules, `null` for a missing badge and rank as the server sends, `[]` for no related products, cheapest first and then by id (read, both sides). Two limits:
- The server also sends `null` for all texts when the graph was seeded before the texts existed, and it starts all the same. I ran the pages with that answer: no crash, but nameless filters and tiles. Seed and run `verify_catalog.sh` before a demo; U8 should check it.
- The stubbed `/state` lacks `language`, `languageLocked` and `visit`. These pages do not use them; part 2 must add them.

**6. The departures.** All reasonable.

| Departure | Ruling |
|---|---|
| "Free shipping from $150" | better than the demo's "over": the rule includes $150 exactly (FR-14) |
| "New drop · For late nights" | good; "Winter 2026" would age |
| second button to audio | the shop has no drones; audio has a featured best seller |
| message for an unknown category | clearer than an empty list |
| category sentences in the locale files | fine; they are the shop's voice, and a new category simply has none |
| quantity corrected to 1–20 | right, apart from P-1 |

### The fixes of L-1 to L-6

All six are in place (read), and each has a test that the developer's planted fault turns red (`mutants.txt`, `mutants2.txt`; read, not repeated). The font check no longer uses `document.fonts.check()`. One recorded result proves less than it says: "photo takes no room before it arrives" went red only through the race described in question 1. I planted that fault again and ran the repaired live test: it fails for the right reason, twice (proportion 306 instead of 1.5).

### Runs

- Type check and build: clean. Vitest: 400 passed in 34 files.
- Playwright on my own bundle, one worker: `store-pages.spec.ts` 39 passed in the three sizes; the two tests of question 1, five times each. The rest of the shell's and the presenter page's browser tests I read only in the developer's closing run.
- Not run: a real server, Firefox, Safari, a real phone, a screen reader. The photos' licences were read in the list, not checked at the source; each photo I saw shows its kind of product, and all 15 are 1500x1000.

### What is solid

The pages match the demo closely at 1440 and 360 px. Loading, failure, an empty shop, an unknown category and an unknown product each have their own state, and none of them shows a fact that is not true. The tests write their expected names, prices and orders out by hand, and the browser tests read the content file themselves.

### Open questions

None.

### Proposed REVIEW.md lines

For `salesperson/REVIEW.md`, *Always check*:

- A field that corrects itself when it loses the focus is tested by typing a bad value and clicking the submit button directly, not only with Enter; the click finds the value already corrected (P-1).
- A page or part that shows new text is opened at a 24 px browser font on 320, 360 and 390 px in all three languages; a header-only or list-only check is a bound, not proof (P-3).

## U5b part 2 — how the shop's agent runs a turn

> 2026-12-25, `analyst`. Reviewed: the frozen copy of `shop_turn.py`, `executor.py`, `tools.py`, `repository.py` (sorting), `proof_defs.py` (v10), `shop_replies.py`, the four scripts, `docs/SERVER.md` and their tests, baseline `a65a1618`, against plan §3.2, §3.5, §3.6, §3.8, §3.10, §4, method note §3.1 and §7, graph note G4 to G8. The six source files are still the same in the working tree. Not reviewed: part 1 and the wiring in `app.py`, which does not pass the policy yet.

**Verdict: needs changes.** V-1 lets a "yes" to another question place the order. The fix is small. V-2 to V-4 belong in the same round, and V-5 before v10 is published.

CPG: considered, not relevant — `cpg_falkorchat` has no freshness marker and predates this change; `ccg` refuses its login (`store-auth`).

### Blocker

- **V-1 — A "yes" to something else can place the order** (run). When the agent's own words seem to ask for the order, the shop leaves its question out but still stores the summary. `_ASKS_TO_ORDER` (`shop_turn.py:98-107`) takes any question with "go ahead", "proceed" or "place it" for that. After "I want to order", each of these removed "Shall I place this order?":
  - "Would you like to go ahead and pick a mouse pad?"
  - "Shall I go ahead and save that address for next time?"
  - "Do you want to proceed with a keyboard?"
  - "Should the courier place it at the door?"

  The visitor sees cart, address and that question. On "yes" the scripted model called `place_order`, and the order was placed. A real model is pushed the same way, because CONTEXT then says that the shop asked "Shall I place this order?". By reading, Portuguese "posso seguir / prosseguir" and Spanish "procedo / sigo adelante" are as open.

  A second way (run): the agent asks for the order and adds a faulty question. The faulty one becomes "Do you mean Gaming Mouse Pad XL?", so the message ends on that, and "yes" orders.

  *Fix, tried:* a message that stores a summary must end on the order question. Only the agent's **last** sentence may replace the shop's question; the open phrases count only as a whole question ("Shall I go ahead?"); and when a faulty question was cut, the shop's own question always follows. The worst result is a question asked twice. The new test needs these sentences in all three languages.

### Major

- **V-2 — Correct amounts from `query_graph_data` are deleted, and the visitor gets "I could not answer that"** (run). `_queried` keeps only rows that name products, so an average, highest or lowest price is unknown to the amount check. For "What is your highest price?" the tool returned 349.99 and the agent wrote "The answer is $349.99." twice; both were rejected. The same happened with 19.99 (lowest) and 107.32 (average). The rewrite request says "use only prices the tools returned", which the agent had done. The v10 prompt sends such questions to this tool, and plan §3.6 d allows "a price in this turn's results". *Fix, tried:* pass the decimal numbers of the rows to the check as prices. Not whole numbers: a count of 1 would allow $1 to $20.
- **V-3 — Four rules that protect an order can be broken without a red test** (run). This is the gap of U4-1 again, now where the agent asks. Green in `test_shop_turn.py`, `test_executor_turn_policy.py` and `test_shop_tools.py`:
  - the address arrives after a click changed the cart, and the cart is no longer compared (`_agreed`, second case);
  - the summary comes from a second cart read, after the message was posted;
  - the question "Add 1 more?" stores a summary, so "yes" could order;
  - the agent's own question with the address, or for it, stores no summary, so "yes" never orders.

  *Fix, ready:* `test_v5_candidates.py` (5 tests, `scratch/u5b2-review/copy/falkor-chat/server/tests/`). They pass on the code, and each fault turns at least one red.
- **V-4 — `start_demo.sh` and `seed_salesperson.sh` publish v10 to the live graph before its prompt is final** (read). Both default to v10, to port 6379 and to `reference`. A published prompt cannot change, so one normal start of the shop uses up v10 and any later correction needs v11. Plan §4 forbids this until the review passes, and `falkor-chat/REVIEW.md` names this case. Only a comment in `proof_defs.py` says so. Until the wiring lands it is worse: v10 without the policy orders at the first request, without address or question, and shows no names or prices (run). *Suggestion, not tried:* mark the definition as a draft beside `SALESPERSON_DEF`; the seed refuses a draft on `reference` unless told otherwise; the mark goes with the paid trials. Until then, nobody runs either script against 6379 from this tree.

### Minor

- **V-5 — Three sentences of v10 are untrue or leave a gap** (first two run up to what the model is given; how a real model reacts is not known):
  - *"Never say that an order was placed unless `place_order` returned it in this turn."* A visitor who asks "did my order go through?" one message later has an order, and the model sees it in the `Shop` line, but may not say so. No tool reads orders. If it calls `place_order` to find out, it is told "No order was placed: the cart is empty", which invites a false no. Add "or the shop's note says so", and make `_NOTHING_TO_ORDER` speak of this call only.
  - *"The shop itself shows … names, prices … whenever your tools returned them."* Not when the turn also changed a listed product: "add the mouse and show me the peripherals" gives no list, while the agent, as told, says "listed above". Amounts and counts from `query_graph_data` are never shown either. Say what is shown, or keep the list when more than the changed product was in it.
  - *"Only add … what the customer asked for in their current message."* A "yes" to "Add 1 more?" names nothing. Add: or agreed to when the shop asked about it.
- **V-6 — The gap with "pro" is not small in Portuguese** (run). "Adiciona o teclado **pro** meu carrinho", "Quero o SSD **pro** meu pai": with the Wireless Mouse Pro in the cart, a wrong repeat of the mouse passes, whatever was asked for. *Fix, tried:* do not count "pro" as a word of the name; at worst the shop asks once more.
- **V-7 — If the answer to a cart change is lost, the visitor is not told of the change** (run, for add, remove, remove a line, clear). The change is saved, the turn fails, and at most the price line appears. A visitor who sends the message again gets the product twice. *Fix, tried:* remember a cart write without an answer, as for orders, and show the live cart in `finish`.
- **V-8 — The policy also speaks for steps that may not post** (run). A step without `post_message` that ends in plain text makes the shop post "I could not answer that". The shop's server runs only the salesperson today, so nobody sees it yet. *Fix, not tried:* `_finish_turn` posts only if the step has `post_message`.

### Nits

- **V-9** — A `post_message` whose text is `null` shows the visitor "None" (run).
- **V-10** — `docs/QUERIES.md` §15.2 still sorts by price alone. `README.md` and `AGENTS.md` still say `salesperson@v9`; `docs/SERVER.md`'s tool table lacks `badge` and the product page. Due at the feature's close.

### Answers to the questions

1. **Order without confirmation, or twice?** Not confirmed: yes, V-1. Otherwise not found. 196 random turns (cart clicks between steps, order answers lost once or twice, model errors, several calls at once, windows of 1 to 12) placed 20 orders: at most one per turn, each with exactly the summary stored under the agent's latest message. A click between the policy's check and the order, a summary that was not saved, and a changed price all lead to a new question. Two limits of the plan's rule, both run: the policy does not read the answer, so a model that calls `place_order` on "No, not yet!" orders; and an address the model shortens ("Elm Street 12" from "Elm Street 12, apt 4, Springfield") is accepted. The receipt shows it. A reset waits for the turn (read; tested in U3 and U4).
2. **Changed and not told, or told twice?** Not told: only V-7, and a removal in the same turn as an order that leaves the cart empty (the plan's rule). Told twice: no fact in the random turns except the cart itself, after a further change or look.
3. **Wrong facts, or good answers deleted?** Language, page texts, cart at posting time and orders are passed correctly, and each has a test that fails without it. Deleted: V-2. Also a bare amount or a sum about products looked up in an *earlier* message ("$60 more"); that is the plan's rule, and the rewrite gives the agent the chance to look again. If only the agent's words are cut and a facts line remains, the visitor's question stays unanswered without a word (the plan's rule).
4. **Repeated additions.** With the other product's full name: held in all 210 pairs. With a shortened name: let through only among products that share a word (mouse / mouse pad / charging pad, the two hubs), as described. "pro" is larger than described: V-6. When the visitor asks for more without the name ("one more", "make it 2", "otro más"), the shop asks once, and a yes adds it.
5. **Facts as the agent's own words, valid sequences?** Never, and always (run on every request of the 196 turns, with checkouts and windows from 1 to 12): starts with the visitor, alternates, no empty text, every tool call answered. Checked against the plan's rules, not by sending anything to Anthropic.
6. **Other workflows.** Same messages as before without a policy. The two changed tools are granted only to the salesperson; the longer answer and the fixed order of equal prices are acceptable. The one exception is v10 itself without the policy (V-4).
7. **Prompt.** V-5. Tools, sources of ids, shop rules and `pendingQuestion` agree with the code, apart from V-1's false question. I saw nothing written for one particular model.
8. **Scripts.** `verify` only reads. `seed` and `start_demo.sh`: V-4. The new presenter text is right, and the command it names exists (read).
9. **The developer's departures.** All four are fine: `failed` keeps half-checked words out of a failed turn; `None` avoids an empty second message; `Hold.code` serves the reader of a run; putting back what was taken out in the same turn is needed for "make it 3". Not asking for the address in the prompt is right, because the shop asks.

### For the wiring

- Pass policy, window of 12 and record together, and test on the built app that a first "I want to order" places nothing.
- A conversation that is waiting when the shop is upgraded continues with v9's prompt under the new policy (read, `trigger.py:76`). Reset everyone before the first start with v10.

### Can the tests be trusted?

Mostly. 34 planted faults: 25 red, 9 green. Four are V-3. Four change nothing today: two checks that back each other up, the address read again after posting, and `mentions`, which the prompt forbids. One is a small gap: "You already have N" counted from the start of the turn instead of now.

### Runs

- `test_shop_turn.py`, `test_executor_turn_policy.py`, `test_shop_tools.py`, `test_shop_replies.py`: 308 passed.
- The executor, tool, service, salesperson, storefront, trigger, query-copy and `start_demo` tests (14 files): 903 passed, 1 left out (it needs a live model).
- With the fixes of V-1, V-2, V-6 and V-7 together (`scratch/u5b2-review/tried-fixes.diff`): `test_shop_turn.py`, `test_executor_turn_policy.py` and my five tests, 262 passed. The existing tests barely constrain these fixes, so each needs its own.
- **Not run:** the rest of the suite, `test_queries.sh`, seed and verify against a graph, any real model.
- All on port 6398, which did not restart, with the test copies' graph deletion taken out. Left there: `ws:` and `reference-` with `v5r`, `v5f`, `v5m0` to `v5m3`.

### What is solid

The one way to an order always hands over the stored summary, and `shown=None` cannot be reached. A lost message is found instead of repeated. A failed turn still tells what it did. The parts for the model cannot be written by the model.

### Open questions

None.

### Proposed REVIEW.md lines

Source: V-1; V-2; V-3 with U4-1 (one line for both; it replaces the line proposed under U4). `falkor-chat/REVIEW.md`, *Always check*, additions:

- A pattern that lets the model's words stand in for a question the shop must ask is fed questions about something else with the same words ("go ahead and …?"), and the message that stores the authorisation must end on the order question.
- A check that deletes the model's words is run on a correct answer from every tool the prompt names, aggregates included.
- Where a stored record authorises what a message showed (`Cart.shownSummary`), every writer of it has a test that changes the source before each later read, and one that no other question stores it.

### Pass 2 — 2026-12-26

**Reviewed:** the rework of `shop_turn.py`, `executor.py`, `proof_defs.py`, `seed_salesperson.sh`, the wiring in `app.py` and their tests, in `u5b2-frozen2`; `falkorchat/`, `scripts/` and `tests/` are the same in the working tree. **Verdict: approve with suggestions.** No wrong order was found. V-12 must be closed before anyone tries the draft on this machine's live store, V-11 before v10 is final. CPG: considered, not relevant — `cpg_falkorchat` has no freshness marker and predates this change; ccg refuses its login (store-auth).

**Earlier findings**
- **V-1 — fixed** (run). 47 wrong questions in three languages, directly against `_asks`: none is taken for the shop's (two questions in one sentence, "order" about something else, another product or address, a closing sentence, "Shall I go ahead?"). In 13 full turns with such words the message ended on the shop's own address and question, also where the check had cut the agent's question. If the model posts twice, "yes" to the second message orders nothing. 16 further random conversations of 14 turns (at least 15 orders) with these questions mixed in: no order that was not shown and agreed to.
- **V-2 — fixed for what it reported** (run). "The average price is $107.32." passes; "The Wireless Mouse Pro costs $107.32." or "$34.99" is stopped, also beside an average. What remains is V-11.
- **V-3 — fixed** (run). All four planted faults turn a test red.
- **V-4 — half fixed** (run). Nothing reaches `reference` by accident any more. The workspace is still open: V-12.
- **V-5 — fixed** (read, and run up to what the model is given). The three sentences are true now. The agent may name products and prices itself when the list is left out; the check lets them through.
- **V-6, V-7, V-8, V-9 — fixed** (run). Undoing V-6, V-7 or V-8 turns a test red; V-9's test passes, and I planted no fault for it.
- **V-10** — still due at the feature's close.
- **W-1, the `executor.py` half — fixed** (run). An error with an address, a key and the provider's answer, raised in the model call, in a tool's own model call, in a guard and at the end of a turn, in a workflow without the shop: only "http 400" is left in the run's note, the returned result and the log with its traceback. In the built shop also in the turn record. Taking away any of the three guards turns a test red.

**New**
- **V-12, major — The way to try the draft that the refusal names uses up v10 in the workspace** (run). The block looks only at the reference graph, and its message says to use another one. The seed also writes v10 as a create-only snapshot into the workspace, and the shop runs that snapshot. I seeded the draft with another reference graph, changed one sentence of the prompt and seeded the same workspace again with a fresh reference graph: the seed reported success, the workspace kept the draft, and `verify_salesperson.sh` failed with "bump the version". So `FALKORCHAT_REFERENCE_GRAPH=reference-try` with `start_demo.sh` and its usual workspace spoils that workspace for the final v10, and its next normal start stops at the verify step. Plan §4 forbids both graphs ("`reference` or `ws:demo`"). *Suggestion, not tried:* refuse the draft for the workspace `demo` too, unless the switch is set, and name both variables in the message. One test per graph.
- **V-11, minor — A true average in one sentence with a product is still deleted** (run). "The average price is $107.32, and the Wireless Mouse Pro costs $29.99.", both right: the check ties $107.32 to the mouse. The agent gets one rewrite. Written as two sentences it passes; repeated, the visitor gets "I could not answer that", or only the price line if the mouse was looked up. The fault text says "with the product or label they belong to", which the agent had done. This is the price of stopping wrong prices, so I would not loosen the check. *Suggestion, not tried:* say in the prompt, beside "say those yourself", and in the fault text: write such a figure in a sentence of its own, without a product name.
- **V-13, minor — Other workflows lose the only explanation of a refused call** (run). For "model not loaded" or "too many tokens" the chat server's log and run note now say only "http 400". Nothing else keeps the text. This follows from the decision "for all workflows"; if a local provider's text is wanted for repairs, that is the coordinator's choice. `docs/SERVER.md`'s row on a fault during the drive (`<type>: <message>`) should say that a provider's message is reduced to kind and status, at the feature's close.

**The questions**
- **Another path to `reference`?** `start_demo.sh` goes through the seed. `seed_workflows.sh` publishes other definitions, and the dry run uses its own graphs (read). `POST /workflow-defs` of the chat server can publish anything, v10 included, but only if someone sends the definition; the shop's server does not offer it (read).
- **Anything left of W-1?** Not in the executor. The background jobs (embedding, extraction) and the plain responder still log their errors in full; they are outside this change (read).
- **Wiring?** Policy, window, recorder, and the recorder handed to the policy: without any one of them `test_shop_app.py` is red; also when the policy is on without the storefront. In the built app "I want to order" places nothing even when the agent says "Done, it is ordered!"; it shows cart, address and question, and "yes" then places exactly that order (run, my own test; the suite only orders after checkout).
- **The fixes against each other?** An average, a false price and "Shall I place this order?" in one message: the false price goes, the average stays, the shop's question comes last (run).

**Runs:** the five test files of this unit, `test_shop_replies.py` and my five candidates: 386 passed. The 14 related files: 1,217 passed. 21 planted faults, all red. **Not run:** the rest of the suite, `test_queries.sh`, any real model, so how a model follows the new sentences is not known. All on port 6398, which did not restart. Left there besides the graphs of pass 1: `ws:v6r`, `ws:v6s`, `ws:v6live`, `reference-v6r`, `reference-v6s`, `reference-v6try`, `reference-v6final`.

**Proposed REVIEW.md line.** Source: V-12. `falkor-chat/REVIEW.md`, *Always check*: a guard against publishing a create-only definition covers every graph the script writes it to, the workspace snapshot included.

## U5b part 1 — recording, spending, retries and the choice of model

> 2026-12-26, `analyst`. Reviewed: the frozen copy of `turn_record.py`, `spend.py`, `modelconfig.py`, `retry.py`, `config.py`, `app.py`, `set_shop_model.*`, `ensure_demo_models.*`, the model part of `start_demo.sh` and their tests, baseline `a65a1618`, against plan §3.8 to §3.10 and §4 and method note §7.3. These source files and scripts were the same in the working tree when checked. Not reviewed: the policy, executor and tools (part 2), and the lines in `app.py` that pass policy, window and record to the executor.

**Verdict: approve with suggestions.** No blocker: every attempt of a call by the shop's server to a provider at a public address gets its row. Fix W-1 before the first paid call. Settle W-2 and W-4 before the first measured run.

CPG: considered, not relevant — `cpg_falkorchat` has no freshness marker and predates these files; `ccg` refuses its login (`store-auth`).

### Major

- **W-1 — After a failed call, the turn record holds the provider's address, and with a badly formed key the key itself** (run, invented keys). The `answer` line is clean. The `turn_end` line is not: `executor.py:1036` writes `repr(exc)`, and that text names the URL and quotes the provider's answer. If the key has a line break, for example a `\r` from a variable set out of a file with Windows line ends (`{file:…}` is trimmed, `{env:…}` is not), the text is `Invalid header value b'Bearer sk-invented-crlf\r'`. The same text goes to the log with the traceback. §3.10 and the head of `turn_record.py` promise neither. The runner also prints `failure`.
  - *Fix, tried:* (a) in the executor, for a `ProviderCallError` write only its kind and status, as `turn_record._failure` does, and keep `repr` for other errors; (b) in `modelconfig._auth_headers`, refuse a header value with characters that cannot be sent, naming the provider and header but not the value. With both, no key was left in the record or the log, and `test_turn_record.py`, `test_executor_turn_policy.py` and `test_modelconfig.py` pass.
  - *Test:* `test_no_key_header_or_address_is_in_the_file` calls the client directly, so it never sees `turn_end`. Run it through the executor, with a failing provider and with such a key.
  - (a) is in the other developer's file.

### Minor

- **W-2 — `commit` does not say which code ran** (read). It is `git rev-parse HEAD`, also when the code is not committed, as now. Two runs of different code then look like one version to `server_problems`. Enough for prompt trials, not for a measured run. *Suggestion, not tried:* also write a checksum of the server's `*.py` files and of the model overlay, and let the runner refuse a batch if it changes. Or commit before each measured run and have the runner refuse uncommitted files.
- **W-3 — Two ways to spend without a row in the real record**
  - *Any process without the storefront* (read; `test_a_gateway_built_without_a_counter_is_blocked_too` pins it). A development server started on `ws:demo` answers its workflows with the Haiku chosen there, and nothing is counted or said. The same holds for an evaluation script with a hosted model. This is the limit noted under U0a; the choice stored in the workspace makes it easier to meet. *Before the paid runs:* start nothing but the storefront on a workspace with a paid model. *Suggestion:* `from_env` builds the counter for a test record already; doing so for every record closes it. That changes "with the storefront enabled" in §3.9, so it is the coordinator's decision.
  - *A name that moves* (run). With an ordinary record, a name that is local when `is_local_address` asks and public when the call connects is paid without a row; the turn record showed US$0.0028 and the spending record nothing. It cannot happen with `api.anthropic.com`. *Fix, tried:* send local calls through `open_local_only` with every record. The call is then refused, and `test_spend_wiring.py`, `test_spend_test_record.py` and `test_turn_record.py` pass.
- **W-4 — Nobody looks at the model name the provider reports** (read). `model` in the `answer` line is the model we asked for. `reportedModel` has what the provider says, but no reader in `salesperson/scripts/` uses it, so another model behind the same name would not be noticed. *Suggestion:* the runner's report lists the names seen, and a change within a run is a problem.
- **W-5 — Retries have no limit on the total time** (run, shortened: three slow `503` with a limit of 2 s took 17.7 s). A timeout is not repeated, but a `504` or a connection lost just before the 180 s is, twice. By calculation one call can then take about 9 minutes, hold one of the four turn workers, and keep a reset from working, which waits 30 s. Quick refusals, the usual case, cost 10 to 15 s for each call that fails three times. *Fix, tried on `call_with_retry` alone:* retry only while less than about 30 s have passed since the first attempt. Its `keep_going` parameter does it, but the log line then speaks of a "document" and needs other words.

### Nits

- **W-6** — `FALKORCHAT_TURN_RECORD` set to the spending record's file is accepted (run). The money survived: 150 calls, right total, file intact. But 126 of the 150 `answer` lines were overwritten without a word. Refuse equal paths at start.
- **W-7** — One rule has no test (run): in `_connect_local`, `all` changed to `any` stays green. A name with a local and a public answer at the second look could then be reached. Add a second answer of that kind to the "leads elsewhere" test.
- **W-8** — The start line `model provider …: baseURL …` prints a password written into the address (run). This was so before; W-1's check is a good place to refuse it.
- **W-9** — `set_shop_model` reads the other overrides and writes them back in two steps (read). A change by `embedding_migration` between them is lost. Both are run by hand; a comment is enough.

### Answers to the questions

1. **Paid without a row, or with a test record in use?** Without a row: W-3 only. With a test record nothing left this machine or its private networks: other addresses, redirects, a proxy, a moving name, a fallback chain and the embedder are all refused (run by the unit's tests, which I read; the mutant without the special connection goes red). Two limits: a program on this machine that forwards to a provider is taken for local, so do not point the shop at one; and scripts that build a `ModelGateway` without `from_env` (`test_guard_calibration_live.py`, `probe_ministral_judge.py`) or call a provider themselves are outside the rule.
2. **Each attempt once, same cost in both files?** Yes. 120 turns through two counters with random `503`, `429` and lost connections: 198 requests, 198 rows, 198 `answer` lines, 63 unknown in both, US$54.000000000 in both. They differ only in the moving-name case of W-3, and for local calls with an ordinary record, which are in the turn file only.
3. **Warnings once?** Yes. In the same run the record had each of the ten steps once, and each server said each once. A restarted server lists the open ones in one line and does not repeat them. S-7 and S-8 are closed: undoing either fix turns its new test red.
4. **Key, header or address?** Not in the `answer` lines. Yes in `turn_end` and the log: W-1. The address and the provider's text are also in each retry line of the log, as before for background calls.
5. **Can the recorder stop, slow or change a reply?** I found no way. A full disk (simulated by a file size limit), an unusable path or a value that cannot be written gives a log line and no error. A line of 20,000 characters took at most 13 ms; eight results of 20 MB at once, 4.2 s at worst. Three processes wrote 600 long lines whole. A full disk leaves one cut line, which the reader refuses by number, as documented. A disk that hangs would hold up every turn (read). **Wrong turn:** no; threads used again, turns inside turns and two visitors at once are tested, and I found nothing in the server that carries a turn to another thread.
6. **Another model unnoticed?** Not by configuration: the choice wins over everything, one that cannot be resolved fails instead of falling back, and `answer.model` and `--expect-model` show it. By the provider: W-4. `set_shop_model` keeps the other three overrides, and the embedding pin that `start_demo.sh` runs later keeps the shop's. `start_demo.sh` (the real `--check` output matched against its pattern): no choice, stops with the command; local, goes on with 2 workers; paid without a price or with a mistyped name, stops; unknown provider, cannot be chosen and stops if stored. A mistyped *local* model passes this step and is left to the LM Studio step.
7. **Time limits, and only harmless repeats?** I found no 60 s limit in the page. It asks for the state every 2 s, and each of its own requests has 20 s; the turn runs apart from them, so no request breaks. The wait itself: W-5. Only the model call is repeated, never a tool. One that breaks off after the provider worked is paid twice and counted as unknown plus known.
8. **The developer's departures**
   - *Test record blocks every process that uses `from_env`:* right, and safer than the plan.
   - *Retries only for agent, query generator and judge:* right; extraction and embedding have their own.
   - *`reportedModel`, `failure`:* fine, the reader accepts more fields. W-4 to make use of the first.
   - *`free` row after an address change:* fine; the call did not leave, and the turn file says `refused` with cost 0.
   - *`commit`:* not enough for a measured run, W-2.
   - *`start_demo.sh` stops on a new machine:* right, it is the plan's rule, and the message names both steps in order.

### Can the tests be trusted?

Yes. 14 planted faults, 12 red. The two green ones are W-7 and the recorder's own lock, without which whole lines still arrive because each is one write.

### Runs

- `test_turn_record.py`, `test_spend_test_record.py`, `test_shop_model_calls.py`, `test_set_shop_model_script.py`, `test_spend.py`, `test_spend_wiring.py`, `test_start_demo_script.py`: 420 passed, 1 failed. The failure is the comparison of `commit` with git, because the copy is no git repository.
- `test_modelconfig.py`, `test_opencode_config_resolution.py`, `test_ensure_demo_models_script.py`: 178 passed.
- **Not run:** the rest of the suite, the real `start_demo.sh`, a whole turn over HTTP, the dry run of §3.10 with the runner (part 3), LM Studio, any real model. Nothing was sent to a provider. The owner's record still does not exist.
- Port 6398 only, with the graph deletion taken out of the test copies. Left there: `ws:rev-u5b1-model`, `ws:rev-u5b1-ensure`.

### What is solid

One place builds every connection, and the recorder is outside the counter, so what is retried, refused or lost shows in both files. The refusal is not a provider error, so neither a retry nor a second model can hide it. One function says which model answers, for server and scripts alike.

### Open questions

- W-3: count paid calls in every process, or only in the shop's server? The coordinator decides.

### Proposed REVIEW.md lines

Source: W-1; W-5. `falkor-chat/REVIEW.md`, *Always check*, additions:

- A claim that a file or log holds no key or address is tested through the outermost writer with a provider that fails, and once with a key that `http.client` refuses (`\r` at its end); the client's own line is a bound.
- A retry added to a call someone waits for is checked against a failure that comes just before the call's own time limit, and the longest total wait is stated.

### Pass 2 — 2026-12-26

**Reviewed:** only the rework of `spend.py`, `modelconfig.py`, `retry.py`, `turn_record.py`, the recorder line in `app.py` and their tests; the five source files are the same in the working tree. **Verdict: approve with suggestions.** Nothing here blocks the paid calls. The other half of W-1 still must land first. CPG: considered, not relevant — as in pass 1.

**Earlier findings**
- **W-1, this half — fixed** (run). A key with a line break, a control character or a character outside latin-1 is refused before anything is sent, without a row and without showing it. The shop's retry lines name model and kind only. `turn_end` still depends on the change in `executor.py` (not reviewed).
- **W-3, moving name — fixed** (run): refused, nothing sent. The first case (a process without the storefront) stays the coordinator's decision.
- **W-5 — fixed** (run with a simulated clock). No attempt starts later than 30 s after the first one began: three quick failures still give three attempts, a failure after 29 s or 179 s gives one. The longest wait for one call is now about 30 s plus one 180 s limit, instead of about 9 minutes.
- **W-6 — fixed** (run), also through a hard link or a symbolic link.
- **W-7 — fixed**: the changed rule turns the new test red.
- **W-8 — fixed** (run). Every form tried with a name or password is refused and not shown. A key in the *query* of an address (`…/v1?key=…`) is still accepted and logged.
- **W-2, W-4, W-9** — not part of this round.

**New**
- **W-10, minor — Each local call now costs about 19 ms of processor time instead of 1** (run). On this loaded machine that was about 130 ms on the clock instead of 10. `open_local_only` builds its opener for every call, and Python loads all certificates each time, for `http` too. Hosted calls are not affected, and beside a model's answer it is little, but a load run on the stub measures it. *Fix, tried:* build the opener once for the module; the time is then as before.
- **W-11, nit — A name that leads only to a link-local IPv6 address (`fe80::…`) no longer works** (run; it did before). `_connect_local` drops the network interface from the address. It can happen with `.local` names; if the name also has an IPv4 address, the next one is tried. *Fix, tried:* add `%<interface number>` to the host when there is one. With both fixes the two spending test files pass (85).

**The questions**
- **A paid attempt without a row?** Not found for the shop's server: public address, moving in either direction, through a proxy. **A row without an attempt?** One: with a test record, a name that moves after the check leaves a `free` row, without cost. With the ordinary record none; that call has no row, and its `answer` line says `refused`.
- **Real local models?** They work, with either kind of record: `localhost`, a private address (`172.17.0.1`), this machine's own name, a WSL-like name leading to a private address, and local `https` with a trusted certificate. Tried with a stub, not with LM Studio or a real WSL. The exception is W-11.
- **Proxy for the real provider?** Still used, for `http` and `https`, and counted. If the proxy refuses the tunnel, the cost is unknown, which is the safe side.
- **Time?** The address check takes 0.1 ms. A hosted call is otherwise built as before; a local one, W-10.
- **What goes beyond my proposals:** all right. Local calls without the environment's proxy and without redirects are what "local" should mean. Refusing an address with a password takes nothing away, because such an address never worked (run). It also refuses for a provider nobody uses, and then nothing that reads the file starts; the message names the provider, and an address in the overlay's `providers` gets around it without touching the shared file (run).

**Runs:** the six test files of this unit without the scripts, `test_modelconfig.py`, `test_retry.py`, `test_transport.py`, `test_set_shop_model_script.py`: 628 passed, 1 failed (the comparison with git, as in pass 1). Eight planted faults, all red. Not run: the other script tests, whose files did not change, and what pass 1 lists.

## U5b part 3 — the runner, the stub agent, the money rules and the dry run

> 2026-12-26, `analyst`. Reviewed: the frozen copy of `agent_run.py`, `paid_run.py`, `live_run.py`, `shop_client.py`, `facts_blocks.py`, `stub_shop_agent.py`, `stub_llm_server.py`, `dry_run.py`, the four older live scripts and their tests, baseline `ba5f24cb`, against plan §3.8 to §3.10, §4, §5.2, §5.3, test plan §5, §5.1, §6.1 and method note §2, §4, §6, §7.3, §8. The nine files other than the older probes were the same in the working tree when checked. `agent_record.py` is being changed by someone else and was only read.

**Verdict: needs changes.** The core is sound: no message or click was sent twice in any kill tried, and `agent_run.py` keeps to its budget. But one start check is missing that would let it play in the owner's demo shop (X-1), the cost check can be switched off without a word (X-2), and the dry run, which is the gate for the recorder, does not see two values it exists to check (X-3). Fix X-1 to X-5 before the first paid call and X-6 before U6; X-7 before an older script is used on a paid model.

CPG: considered, not relevant — no graph covers `salesperson/`; `ccg` refuses its login (`store-auth`).

### Major

- **X-1 — Nothing keeps a paid run away from `ws:demo` on port 6379, or ties `--base-url` to the checked server** (run). `start_paid` (`live_run.py:52`) checks neither `--ws` nor `--graph-port`, and both can come from the shell's `FALKORCHAT_WS_ID` and `FALKORDB_PORT`. With `--ws demo --graph-port 6379` the run started and played (fake shop, no database). Test plan §4 forbids that database.
  - *Wrong address:* `check_server` proves that the process in the turn record runs, not that it answers at `--base-url`, whose default is port 8000. Tried with two servers on 6398, same key and spending record: the runner stopped before any message, but had already created a visitor in the other workspace.
  - *And after that stop:* the graph check runs only for a visitor who has just joined (`_join`, `agent_run.py:374-381`). With `--resume --cause` it is skipped and a paid message goes to the wrong server (run). If the address was corrected instead, the old visitor is unknown there (`401`) and the folder cannot go on (traced).
  - *Fix:* refuse port 6379 and `demo` for every run of these scripts; print workspace, port, address, spending record and its total at the start; check before joining that the process of the `server` line listens on the port of `--base-url` (from `/proc/<pid>/net/tcp` and `/proc/<pid>/fd`; tried, tells right from wrong). Run the graph check at every start (tried: no message is sent), and let a visitor who fails it be replaced by a new one.
- **X-2 — After any stop with a cause in a conversation, its cost is no longer checked, and nobody is told** (run). `Money.end` (`paid_run.py:466-469`) takes any `--cause` given after any stop that names this conversation as acceptance of a cost difference, also a stop for a wrong opener. Tried: opener stop, `--cause "opener text"`, then US$0.47 of foreign calls in the same conversation. The output says only "played"; the difference of US$0.47 stands in `runner.jsonl`, which no reading tool reads.
  - *Fix, tried:* accept only after a stop for this very difference (`and "key" not in s`; the other stops have a key). The case then stops, and `test_paid_run.py` and `test_live_run.py` pass. Also print every accepted difference and every cause in the report, and add the test.
- **X-3 — The dry run passes with a recorder that mixes up the parts of a reply** (run on the files of a dry run that passed). Method note §7.3 asks for facts blocks, own words and question "told apart", and the reading sheets depend on it. `compare` only joins the three. These changed records still give 0 problems:

  | Change | Lines changed |
  |---|---|
  | facts moved into `ownWords`, `facts` empty | 72 |
  | question moved into `ownWords` | 9 |
  | `replacedQuestion` invented everywhere | 110; no question is replaced in the run, and `not_covered` does not say so |
  | reason of a held call changed to `zzz` | 10 |
  | cart amounts at `turn_start` changed | 108 |
  | `turn_start.time` one hour later (the turn time) | 108 |

  Also never `true` in the run: `standIn`. And the stub answers under the model name it was asked for, so a recorder that copies the request into `reportedModel` passes.
  - *Fix:* compare `ownWords` with the last text sent, less its removed sentences and copied labels (tried: equal on all 108 turns); compare the reason with the one in the tool result, and all amounts of the cart; bound `turn_start.time` by the time of the reply. Let the stub name a dated model (`shop-20260101`, which the rule allows), play a replaced question and a stand-in, and name both in `not_covered`. Add these changes to `CHANGES` in `test_dry_run.py`.
- **X-4 — The 24 kept turns cannot be used after the measurements** (run). `_check_size` (`agent_run.py:907`) counts every message in the folder as a trial, S12's included. After 20 trial turns and `measure`, `--kept-turns` with 12 turns is refused: "128 turns were used for trials". This is just what the 24 are for (note §6). A new folder with a new record gets past it, but counts from zero.
  - *Fix, tried:* count only conversations whose script begins with `trial:`. The 12 turns then play. Add the sequence as a test.
- **X-5 — `--resume` with an edited trials file plays more than the cap** (run). The plan in the journal has names only, and the size is checked only for a new plan. Killed after 1 turn, then resumed with 100 more messages in the same conversation: 102 turns played, no complaint. An edited `shop_agent_scripts.json` is not noticed either (traced). The budget still holds.
  - *Fix:* write a hash of all texts into the `plan` line and refuse another one with `--resume`.
- **X-6 — A conversation whose repeat fails is never played again, and an outage uses up every repeat** (run). Test plan §5 says: the run stops until the cause is found, "then that conversation is played once more". After that stop, `--resume --cause` plays nothing and the run ends normally; the batch stays incomplete. The only way out is attempt 2 of all 36 conversations. An outage makes it likely: with the provider down, all 10 of 10 conversations were set aside one after the other before the first stop.
  - *Fix:* after a stop for a failed repeat, allow one more play once a cause is given; stop when two conversations in a row are set aside. An existing test (`test_when_the_repeat_fails_too_the_run_stops`) fixes today's behaviour and must change. If the plan is meant otherwise, `qa-engineer` corrects the test plan.
- **X-7 — Two ways to call a paid model through the older scripts without a budget** (run).
  - `--local-model` believes the caller. `load_demo.py live --local-model --expect-model anthropic/claude-haiku-5-5` sent all 100 turns of the sweep before it said that the record had grown. With another `FALKORCHAT_SPEND_DB` than the server's it ended with 0 and said nothing. *Fix, tried:* refuse a model that has a price; the tests pass.
  - `load_demo.py stub` has no check at all, only a sentence in its help, and its default address is that of the demo. *Fix:* require a server with a test spending record there too.

### Minor

- **X-8 — "Attempt 2" after a kill can make the whole folder unreadable** (run). Killed between the shop's acceptance of a message and its line in the run log, then `--attempt 2 --cause` instead of finishing first: `RecordError` as a traceback at every start from then on, and every reading tool refuses the files. 4 of 44 kill points in S1. `_give_up` (`agent_run.py:920`) does not look the message up as `_send` does, nor wait for a running turn. *Fix:* do both, and sweep the kill points in a test.
- **X-9 — A click that comes after a fast reply in S11.4 is reported as a fault of the agent** (run). The report says "S11.4: wrong cart", and the batch counts as not whole, although nothing went wrong. The click leaves about 1 s after the message, plus four requests; the five known Haiku turns took 1.7 s or more, so it is unlikely but possible (3 chances per batch). The change under way in `agent_record.py` covers second orders, not this. *Fix:* there, accept the state at `turn_end` if it is the later one without the clicks of the line, and keep it as a note.
- **X-10 — A US$5 stop can be passed by starting in another folder** (run, with a new turn record as well): no `--resume` was asked for. The step is known only to the folder's journal, and test plan §4 asks for new files per run. *Fix:* on the first start in a folder, refuse if the record has a step passed since the last report, or at least print the steps passed.
- **X-11 — The budget has no upper bound, and the journal does not name the spending record** (run, traced). `--budget 1450` is accepted; the US$5 stops then limit the damage. Any file name that is not a test name counts as real, and its total begins at zero, so a wrong setting shared by server and runner hides what was spent. *Fix:* refuse more than 15 without a second, explicit option; write path and total into `opened`, and refuse another path or a smaller total with `--resume`.
- **X-12 — Two runs at once are kept apart only by folder** (traced). With two folders each looks at the total before its own next message, so together they can pass the budget by about one turn (US$0.01); two load runs by a whole load. `agent_run.py` notices the other afterwards by the cost, the older scripts do not. *Fix:* one lock per spending record.
- **X-13 — A paid run does not check its own texts** (traced). `CODE` (`paid_run.py:43`) has the server and its scripts, not `salesperson/scripts/`. Note §2.1 wants the script file committed before U6, and today the runner itself is uncommitted. *Fix:* add the folder.
- **X-14 — A wrong "Added 5 × …" line is not noticed if the same turn places an order** (run). `differing` skips all change lines then (`facts_blocks.py:130`). *Fix:* with one new order, compare them with its products plus what is left in the cart.

### Nits

- All visitors are called "Alex"; note §2.1 says "new name". Harmless, but the note or the code should change.
- `mean` in `_check_size` counts a call of unknown cost as 0, so a batch looks cheaper than it was.
- If the clock is set back between a stop and `--resume --cause`, the cause is not accepted until the time has passed the stop (run). It fails on the safe side.
- An opening message that asks for the address although one is saved is not reported (run). No script reaches that state.
- In the dry run's folder, chats and the stub's log are readable by all; the folder itself is not.

### Answers to the questions

1. **Spending.** `agent_run.py` does not pass `--budget` in any case tried, except by at most the part of one turn that is dearer than any before. Failing record, dead server, other record, other model (also behind the same name), unknown costs, kills and a clock change all stop it. Open: X-1 (wrong server), X-2, X-7 (older scripts), X-10 to X-12.
2. **After a kill.** Nothing was sent twice, lost or assigned to another line: 8 random `SIGKILL`s against the real server and stub left 6 conversations whole, with 31 messages and 31 turns; the developer's sweep over every point passes. Exception: X-8.
3. **§5.1 by row.** *Not met:* "Replaced conversation", the play after a failed repeat (X-6). *Partly:* "Facts blocks" (X-14); "Message line" and "State", when a late click falls after the reply (X-9). *Differently, acceptable:* "Text shown", where on `--resume` a click still owed is sent first and `after` is read then; "Run log", where a conversation given up gets its end only when attempt 2 starts; "First conversation", where every one is checked. *Outside the runner:* reading "after each batch". All other rows are met.
4. **Hidden or caused faults.** Caused: X-9. Hidden: X-14. Expected states, the extra message and the repeats follow the rules. Waiting is right: the shop reserves the turn before it saves the message, and releases it after `turn_end` is written.
5. **Dry run.** It ran here on 6398 and passed (9 conversations, 108 turns, 322 calls, one US$5 stop). It would also pass with the recorders of X-3. Token counts and costs are all different; model names are not.
6. **Workspace.** Only through the shop's routes; the graph is only read (`GRAPH.RO_QUERY`), and `reference` never written. The dry run refuses 6379. The runner does not: with those settings it would make visitors, carts and orders in `ws:demo` (X-1).
7. **Keys.** None found: with an invented presenter key, `agent_run.py` and the older scripts leave it in no file or output. Visitors' tokens are only in `runner.jsonl`, readable by the owner, as documented. The journal copies the whole model settings; for a paid run that is a committed file.
8. **`--cause`.** It cannot by itself repeat a conversation: only a failed turn, another model or a loss in the record does. But any text, even `-`, is accepted, it can hide a cost difference (X-2), and with `--attempt 2` it gives up a batch without a defect having been found. The first attempt stays in the run log and is read; the cause is not in the report.
9. **Departures.** *Code and overlay for paid runs only:* yes, with X-13. *Conversation finished before the US$5 report after a kill:* yes, it is what §3.9 asks. *Unknown calls:* yes, as in §3.9. *Older scripts check rows and models only:* yes, §3.9 asks no more; X-7 is separate. *Overlay from the runner's own environment:* acceptable with one settings file. A cheap addition: compare each `answer` line's cost with the runner's own price for its tokens, which shows a server with another price.

### Can the tests be trusted?

Mostly. Ten planted faults in `paid_run.py` (budget, unknown calls, steps, rows, cost, process age, load) all turn `test_paid_run.py` red. The gaps are sequences across commands: trials, then `measure`, then kept trials; a stop of one kind, then a difference of another; a kill, then attempt 2.

### Runs

- `test_agent_run.py` 62 passed; the other test files of this unit 129 passed. The dry run and a run with kills and a second server, on 6398, in copies outside the repository, ports 8710, 8711 and 8720 to 8722. About 20 planted cases on the fake shop; X-2, X-4, X-7 (first part) and the check in X-1 tried as fixes in another copy.
- No model call, no key file read, 6379 not used; the owner's spending record did not exist before and does not exist now.
- Left on 6398: `ws:u5b3rev`, `ws:u5b3rev-b`, `reference-u5b3rev`.

### What is solid

Intention first, then the act, then a look at the chat or the graph: this is why kills do no harm. The journal is on disk before money is spent. Every refusal says what to do next. The comparison of blocks uses the graph and the catalogue, not the shop's own code.

### Not checked

`check_code` against the real repository; the reading tools and the change under way in `agent_record.py`; the rehearsal of test plan §6.1 as a whole; a paid provider's real failures; the older scripts against a real server; the fixes of X-2 and X-4 with `test_agent_run.py`.

### Open questions

- X-6: is the third play in test plan §5 wanted, or is attempt 2 of the batch enough? I followed the test plan.

### Proposed REVIEW.md lines

Source: X-2, X-3, X-4. Root `REVIEW.md`, *Always check*, additions:

- An override that lets a run go on after a stop (`--cause`, `--force`) is tried with a stop of one kind followed by a fault of another; it may accept only the fault it was given for, and what it accepted is in the report.
- A comparison that proves a recorder is run on real output with each field changed, and with text moved between neighbouring fields; a field that is never set in that output is named as not covered.

### Pass 2 — 2026-12-26

**Reviewed:** the second frozen copy (`u5b3-frozen2`) against the first, `agent_record.py` and `test_reading_chain.py` against `b66267af`, with the server of `2bf15e1e`. The seven main files are the same in the working tree. **Verdict: approve with suggestions.** The first paid trial may start with this runner once the conditions below are met.

CPG: considered, not relevant — no graph covers `salesperson/`; `ccg` refuses its login (`store-auth`).

**Before the first paid trial**
1. Everything under `salesperson/scripts` and `falkor-chat/server` is committed (today the runner itself and `test_modelconfig.py` are not), and the server is started from that commit.
2. Server and runner both get `FALKORCHAT_MODEL_CONFIG` set to the committed `falkor-chat/config/models.json`. This machine has an own `~/.config/graphmind-ai-lab/models.json`, and with it the run is refused. The price of Haiku is known without it (run).
3. A workspace of its own on a test database, not `demo`, not 6379; a turn record; the ordinary spending record.
4. Nobody adds or changes a file in `falkor-chat/server`, `falkor-chat/scripts` or `salesperson/scripts` until the trial is over: one new file there refuses the next start or `--resume` (run). Commits elsewhere do not matter.

**Earlier findings**
- **X-1 — fixed** (run). `demo` and 6379 are refused. With two real servers the wrong address is refused before a visitor is made.
- **X-2 — fixed** (run): the US$0.47 stops the run although a cause was given for the opener; causes and accepted differences are in the report.
- **X-3 — fixed** (run): every change in my table now gives problems. Still unnoticed: a changed rule or cut sentence inside a `check` line's faults, a failure's text, `threadId`. None decides a verdict alone.
- **X-4 — fixed** (run): the kept turns play after `measure`.
- **X-5 — fixed** (run): edited texts are refused with `--resume`.
- **X-6 — fixed** (run): one more play per cause; in an outage the run stops after 2 conversations, not 10.
- **X-7 — fixed for models with a price** (run); the rest is X-17.
- **X-8 — fixed** (run): readable after each of the 44 kill points.
- **X-9 — fixed** (run): a late click is a note. A different cart, or an order besides the click, is still named.
- **X-10 — fixed** (run) while the shared file exists: X-15.
- **X-11 — fixed** (run): 1450 is refused; path and total are in the journal. **X-12 — fixed** (run): a second folder is refused. **X-13 — fixed** (run). **X-14 — fixed** (run).
- **Nits** — visitor names, unknown costs in `_check_size` and file rights fixed (read). The clock and the opener that asks for a saved address are unchanged (run); harmless.
- *Answered:* X-6, is one more play wanted? → yes, test plan §5 stands. X-11, a budget over 15? → refused outright.

**New, all minor**
- **X-15 — A lost or damaged shared file loses a US$5 stop** (run). The record passed US$10, the run was killed before the report, and the next run used a new folder. With `RECORD.runner.jsonl` deleted, empty, cut off or full of text that is no JSON, it played on without a stop: `_share` (`paid_run.py`) then counts all steps so far as reported. The budget still holds. JSON lines without `steps`, or bytes that are no text, end in a traceback before anything is sent.
  - *Fix:* if the file has no usable step, count none as reported; the cost is one stop too many. Tried: all these cases stop. `test_a_step_reached_before_the_run_began_is_not_reported` and one budget test in `test_live_run.py` expect today's behaviour, so this is a decision for the developer. Ignore rows without `steps`, and refuse an unreadable file with a message.
- **X-16 — A reply whose later state the run log does not have is not named** (run). With `after` null in S1.4 the tally says "passed" and names nothing, even if the agent placed the same order twice, because the server's record has only the latest order. The runner reads `after` before it counts a conversation (read), so only a damaged or hand-made log gets there; but it breaks the reading chain's rule that nothing lost stays silent.
  - *Fix, tried:* a gap "the state after it was not read" in `_turn`. The verdict becomes "not completed", and `test_agent_record.py` passes. Add both cases to `CASES`.
- **X-17 — `load_demo.py` can still spend on a remote model that has no known price** (run). If its spending record is the server's, it stops after the first turn. With another `FALKORCHAT_SPEND_DB` and no `--record`, all 51 messages of a `live --local-model` run went out and it ended with 0 (`stub` uses the same check). Not possible with Haiku.
  - *Fix:* without `--record`, accept only providers that run on this machine, or compare the total with `GET /presenter/spend`.

**The questions**
- **Shared file:** missing or damaged, X-15. In the *same* folder the step is still reported, from the folder's journal. A killed run leaves no lock; it is free at once (run).
- **`load_demo.py` and the demo:** a priced model is refused, a test record costs nothing; else X-17. It changes the demo by two visitors more than before ("Start check" and one warm-up visitor with one turn).
- **Causes:** they can repeat a conversation without limit, but only after a failed turn, another model or a lost line, never for what the agent said (read; run with four failures). It is visible: the report lists each failure with its cause, and the tally says "batch 1 en S5, 3 times" and still counts faults of the replaced plays.
- **`--dry-run` over 15:** cannot reach a real record (run): refused by the server's record and by the runner's, also through a link with a test name. A folder cannot change its record.
- **Second order:** counted as a fault in S1.4, S4.5 and S12.11, also when identical to the first or without a tool line; logged as expected, it is named (run). Exception: X-16. The stopping rule is kept otherwise; the four new rows pass, and `CASE=` selects them.
- **Start check on a normal machine:** possible, under conditions 1, 2 and 4. Caches and logs are ignored by git and do not disturb.

**Runs:** all tests of `salesperson/scripts` in the copy: 470 passed. My earlier cases again, about 30 new ones. The dry run on 6398: passed (9 conversations, 108 turns, 322 calls, one US$5 stop). Real server and stub with 4 `SIGKILL`s: 6 conversations, 31 turns, no fault. No model call, no key file read, 6379 not used, the owner's spending record still does not exist. Left on 6398: `ws:u5b3rev2`, `ws:u5b3rev2-b`, `reference-u5b3rev2`, besides those of pass 1.

**Not checked:** `check_code` against the real repository (run in a copy with its own git); the older scripts against a real server; a paid provider's real failures; the open conditions of the other sections of this document.

## U5b part 2, Pass 3 — 2026-12-26

**Reviewed:** only the correction after the first paid round, uncommitted against `64095426`: `shop_turn.py`, `proof_defs.py` and their tests. **Verdict: approve with suggestions. Round 2 may be played: yes.** Decide V-16 before it, because a later change of the prompt needs another paid round. CPG: considered, not relevant — `cpg_falkorchat` has no freshness marker and predates this change; ccg refuses its login (store-auth).

**New**
- **V-14, minor — An answer in a second message is lost without a trace for the visitor** (run). "Order it. Can I pay by card?": the agent calls `place_order`, posts "Sure.", then posts "The shop has no information about payment." The second message is dropped. The same with "Yes, it has a warranty of 2 years." if the product was looked up before the first message, and after "Add 1 more?". The visitor sees the cart and the question, but no answer, and has to ask again; no order is affected. Plan §3.6 (d) rejected dropping the agent's words for this reason. It should be rare: in round 1 one turn in 38 posted twice, and the prompt now asks for one message. *Choice for the author:* accept it and state it in the plan, or post the words too, with cart and question repeated as for new facts (not tried; it also shows apologies like the one in es-core). In rounds 2 and U6 look for dropped words: the record has them only as a `check` line without a `reply`, not marked as dropped.
- **V-15, minor — The rule also acts when the shop's question is no longer the latest, and misses an address saved in between** (run).
  - After the order question the agent empties the cart and says so; the last message then asks nothing, but every further word is still dropped. The same after "Add 1 more?" followed by another addition.
  - `place_order` without an address, "Sure.", then `save_profile` and "Your address is saved.": the last message still asks for the address just given. "Yes" then brings cart and question again. No wrong order, one round too many. If the agent calls `place_order` again, all is well.

  *Fix, tried* (`scratch/u5b2-review/pass3-tried.diff`): remember what the latest message asks instead of whether anything was ever asked, and count a changed address as something new. Both cases are then right, and `test_shop_turn.py` with my five candidates passes (240). It needs a test for each case.
- **V-16, minor — "After an order … only thank them" also forbids an answer** (read; what a model does with it is not known). A visitor who writes "yes, and when does it arrive?" should get both. The same sentence is right about the receipt. *Suggestion:* "so do not repeat it or give the order ID: thank them, and answer anything else they asked". Likewise "say something short, such as that the address is saved" in `_ASK_FIRST` is also sent when no address was saved in this turn; "if you just saved it" closes that.

**The questions**
1. **A yes to something not seen?** Not found; V-1 stays closed. 19 scripted turns and 2 with the address: the cart changed by the agent or by a click between two posts, the address saved in between, `place_order` again, a rewrite after a fault, the step limit, a model error, the agent's own other question. 40 random conversations of 14 turns, up to 9 steps each, 34 orders: each order was the summary shown in the latest message. If the cart is changed by a click and the second message is dropped, "yes" shows the new cart and asks. A held "one more" after the order question takes its place, and "yes" then orders nothing.
2. **No reply, or a loop?** No silent turn: words are dropped only after something was posted. An insistent agent can post dropped messages until the step limit (8 calls, run); the visitor sees nothing of it, it only costs calls. The model reads "not posted: there is nothing new in this message for the customer; end your turn now": clear about what to do, though not true for V-14. In the next turn it does not see the dropped words.
3. **Words that matter?** Yes, V-14.
4. **Contradictions, copied sentences?** V-16. Plan §3.6 (c) says a second message "carries only new facts"; now it also repeats cart and question, and the words without facts are dropped: one line for the plan's owner. Plan §3.2 and the method note §3 agree with the change. No sentence of a visitor from the trials or U6 is in the prompt or the tool answers (compared by sequences of five words); the only matches are the general wording "shows the cart and asks", in the expected results.
5. **Do the tests fail?** 10 faults planted in the rule: 9 red. The tenth, leaving out `not state.orders`, changes nothing: after a post no order can be placed in the same turn. Taking either new sentence about one message or about the shop's part out of the prompt turns its test red.

**Runs:** `test_shop_turn.py`, scaffold, seed, executor policy, shop tools, built app and my candidates: 385 passed. All on 6398, no real model. **Not run:** the rest of the suite. Left there: `ws:v7r`, `reference-v7r`.

**2026-12-26, second look at the author's own fixes: approve. Round 2 may be played: yes.** No new finding.
- **V-14 — fixed** (run). The answer about payment or the warranty is posted, with the shop's question below it and, for an order or an address, the cart above it. Only an exact repeat is dropped. The price: an agent that keeps posting different words now shows the cart each time (seven copies when I forced it to the step limit), and "sure" after "Sure." counts as new. Count second messages in round 2.
- **V-15 — fixed** (run). After emptying the cart or another addition, further words are posted without a question. An address saved after the question brings the cart and the order question, also when the agent says no more or the model fails; the next "yes" orders. An address with line breaks or outer blanks does not cause a second message.
- **V-16 — fixed** (read, and its tests run): prompt and tool answer both say to answer anything else they asked.
- **Yes to something not seen — not found** (run). My 24 scripted cases, 10 new ones and the 40 random conversations (560 turns, 34 orders): every order was the one shown in the latest message.
- **Post, then closing text — not doubled** (run): plain text, an empty text or the same words after an order, address, "Add 1 more?" or cart message leave one message.
- **The survivor — without effect** (run): with `asks_again` kept whatever the message asks, all 560 random turns gave the same messages and carts; the next question is held back by `state.changed` anyway. Four other faults planted in the new lines each turn a test red.
- **Plan §3.6 (c)** still says a second message "carries only new facts": one line for the plan's owner.
- **Runs:** the same files as above, 393 passed.

### Pass 4 — 2026-12-26 — the agent asks for the order without `place_order`

**Reviewed:** the uncommitted change of `shop_turn.py`, its tests and the recorded conversations against `65634a8e`, with the field `addressQuestionOpen` added meanwhile. **Verdict: needs changes. Round 4 may be played: no, not before V-17 is closed.** CPG: considered, not relevant — `cpg_falkorchat` has no freshness marker and predates this change; ccg refuses its login (store-auth).

**New**
- **V-17, blocker — "Yes" to an either/or question places the order, when a line break, "…" or a list number stands inside the question** (run, in all three languages). `_asks` cuts the text at every line break and after every "." or "…", and looks only at the last piece. These end in `Shall I place the order?` for the code, have one "?", and each "yes" ordered:
  - "Would you like to see more products, or⏎shall I place the order?"; "Quer ver mais produtos ou⏎posso finalizar o pedido?"; "¿Quieres ver más productos o⏎confirmo el pedido?"
  - "What would you like to do:⏎1. See more products⏎2. Place the order?" (also pt-BR, es)
  - "Would you like to see mouse pads... or... shall I place the order?"; "Quando terminar… posso finalizar o pedido?"; "Cuando termines… ¿confirmo el pedido?"
  - "Do you want to change the address before I⏎confirm the order?"

  The same happens after a held `place_order`, where these words replace the shop's question. That part is older; I missed it in Pass 2. The new rule makes it worse, because no `place_order` call is needed any more. Also accepted (run on `_asks`): "No, place the order?", "Later, shall I …?", "I can show you pads. Or, shall I …?", through the free first word `\w+, `; and "Your earlier order was sent. Do you want to confirm **that** order?".

  None of the 74 replies of the paid rounds has such a form, but round 1 and 2 have the same either/or questions on one line. *Fix, tried* (`scratch/u5b2-review/pass4-tried.diff`): what stands before the last sentence must end a sentence (not "…", "etc.", a list number or no mark at all), and the first word comes from a short list (great, so, ok, pronto, listo …). Then none of the ten cases orders by itself; where `place_order` was held, the shop's own question comes below. 292 of 293 tests pass. The one that fails has the cart copied above the question, so the cart lines must be taken out before the check. Leave out "that/ese order" too, and refuse a second "¿". A question missed is only asked twice; this side is the safe one. The tests need these forms, not only one-line ones, for both ways to the question.
- **V-18, nit — The record can say "closed" although a yes orders** (run): if the summary is saved and only its answer is lost, both fields are false and the next "yes" orders. Rare; say so where the field is described.

**The questions**
1. **Orders nobody agreed to:** V-17. Otherwise not found: one-line either/or in three languages, "when you're done?", negations and conditions in one sentence, another product, quotation marks. 14 sequences in one turn (words, another question, an addition, removal, click, new address or a failure after the question; two messages in one answer; a rewrite; plain text) and a checkout from a second tab between: each order was the cart, address and total of the latest message. Changed cart, price or address: shown and asked again (the author's tests, run). My 34 earlier cases pass. 40 random conversations with nine kinds of agent words mixed in: 560 turns, 42 orders, each the summary of the latest message. *What stays by design:* more messages are now open to a yes, so if the model calls `place_order` at a message that is no yes ("what is the warranty?"), the order is placed (run). It was already so after the shop's own question. Read U6 for it.
2. **Longer or doubled replies?** No. Of the 74 recorded replies only 4 meet the rule, all real questions for the order; they gain the cart and address where these were missing. Both recorded conversations now order at the yes, and the third message of each stays as it was (run).
3. **The fields:** each was true exactly when the next yes, or the answer with the address, ordered, in all sequences and tests, apart from V-18. They hold for the moment of the message: a later message or click can close the question. Writing the line after the summary is safe: a failure of the summary is caught, and if the server dies in between, `agent_record.py` treats the turn without an end as broken off and takes the text from the run log (read). It ignores fields it does not know (read); the presenter page and the dashboard do not read these lines.
4. **Do the tests fail?** Yes: 10 faults in the new conditions and in `orderQuestionOpen`, and 2 in `addressQuestionOpen`, all red.

**Runs:** `test_shop_turn.py`, scaffold, candidates, executor policy, shop tools, built app: 428 passed; `test_shop_turn.py` with the second field: 292. All on 6398, no real model. **Not run:** the rest of the suite. No new graphs.

**Proposed REVIEW.md line.** Source: V-17. `falkor-chat/REVIEW.md`, *Always check*: a rule that reads the last sentence of a model's text is tried with the same question broken over lines, with "…" and as a numbered list.

### U5b part 2, Pass 5 — 2026-12-26 — the closed list of plain questions

**Reviewed:** `asks_to_order` and its use in `shop_turn.py`, `test_shop_turn.py`, the recorded conversations and plan §3.10, uncommitted against `65634a8e`. **Verdict: approve with suggestions. Round 4 may be played: yes.** No blocker by this gate's stopping rule. CPG: considered, not relevant — `cpg_falkorchat` is stale and ccg refuses its login (store-auth).

**Earlier findings**
- **V-17 — fixed** (run). None of my ten forms opens an order by itself. After a held `place_order` the shop's own question now stands below them, so the yes answers that one. All other forms of Pass 4 are refused too.
- **V-18 — fixed** (read, run): §3.10 names the case; the record still says "closed" there and the yes orders, as described.
- **V-14, V-15 — still hold** (run): the earlier 24 + 10 scripted cases pass.

**New**
- **V-19, minor — The shop leaves out its address line when the saved address stands anywhere in the agent's words, also as the one *not* to use** (run, three languages, with and without `place_order`). Saved: 12 Elm Street. "This one goes to 5 Oak Ave, Boston, not 12 Elm Street, Springfield, IL 62704. Shall I place the order and send it to this address?" shows no "Delivery address:" line, and a yes orders to Elm Street. The same with "I changed your address from … to …" when nothing was saved. Why not a blocker: the agent must claim a change it did not save *and* repeat the old address in full. In the paid rounds it saved the address in all 15 turns that gave one, but no visitor there changed an address, so this is not measured. It is older than this change, which makes it reachable without `place_order`. *Fix, tried* (`scratch/u5b2-gate5/pass5-tried.diff`): leave the line out only when the words end with the address (it is then inside the question) or already hold that very line. All 455 tests pass and every such message shows the line. Cost: six of the seven recorded order questions already hold the address and would show it twice. It needs a test with two addresses. Worth doing before U6; round 4 need not wait.
- **V-20, minor — More offer words are untested than the author names** (run on the test's own word lists). Taking out "vou" goes unnoticed, but so does taking out any one of "you can", "if you", "let me know", "how about", "que tal", "me avise", "si te", "dime", "quer", "quieres" and some 60 others. Some have no test sentence; others stand beside a second listed word. The effect of a lost word is only the accepted limit below. *Suggestion:* one sentence per group that holds no other listed word, or say in the test that the list is only a sample.
- **V-21, nit — Plan §3.6 (c), "Ordering from the chat", still says that only "the shop's summary" lets `place_order` order.** The agent's own plain question now does too, as §3.2 says. One clause for the plan's owner.

**The questions**
1. **Can another message open an order?** About 150 statements before the question and 67 whole questions, three languages. Every question that opened asks for this order now. Refused: a condition, negation, "or", another address, a quantity or a gift inside the question; quotes, emoji, list marks, an unfinished line or a second question around it. What opens is the plain question after any finished sentence without a listed word: "There is also a cheaper one.", "Você também pode ver outros mouses.", "También podrías añadir una alfombrilla.", "That makes 3 mice.", "It goes to 5 Oak Ave.", "Gift wrapping is included."
   **Is that limit harmless?** Yes for offers. The yes orders exactly the cart, total and address in the same message; the visitor misses the offered product, can order it separately (below $150 with a second $15 shipping) or cancel the order in the order view (FR-9). A wrong statement by the agent stands beside the shop's true cart and address, except in V-19.
2. **Older path and the comparison:** intact. 40 random conversations, 560 turns, 42 orders: each the cart and address of the latest message. A cart, price or address changed afterwards is shown and asked again.
3. **Ordinary questions:** seven of the 74 replies are plain questions for the order, and all seven are kept; four were before. The claim "three more" is right, and safe: "Confirma o pedido para este endereço?" (the saved address stands before it) and twice "¿Confirmas que quieres hacer este pedido?". The either/or replies are rightly refused. So 0 of 7 cost a second confirmation, too few for a rate. Not recognised, and asked twice: "Ready to place the order?", "Everything look right? Shall I …?", an emoji before or after the question, "Finalizo a compra?", "¿Finalizo la compra?", "¿Procedo con el pedido?", "¿Le gustaría que confirme …?". Count these in round 4. "Compra" and "le gustaría" would be safe to add.
4. **Tests:** 27 faults in the conditions and record fields, 25 red. The two that stay green do no harm: the full-width "？" at a sentence's end is also refused by the rule on finished sentences, and an unknown language does not reach this code from the shop. The words: V-20.
5. **Record fields:** each planted fault is red; they agreed with what the next yes did in all sequences, apart from V-18.

**Runs**, one process at a time, on 6398, no real model: `test_shop_turn.py` with the earlier scripts, 631 passed, 3 failed. The three are an old probe of mine for averages that already failed in the first pass and with the previous code; they do not touch orders. **Not run:** the rest of the suite. Left there: `reference-g5`.

**2026-12-26, second look at the author's own fixes: approve. Round 4 may be played: yes.** V-19 — fixed (run): in 72 cases with a misleading or copied address, three languages, with and without `place_order`, every message that a yes ordered from ends with the shop's line for the saved address, or with the shop's whole question holding it; the agent's false words can still stand above that line. V-20 — fixed (run): taking out any single offer word turns the new test red, and removing "you want" changes nothing, because "want" is listed by itself. V-21 stays open for the plan's owner.
Nothing else changed (run): missing-address question, later messages, stored summary and the V-14, V-15 and V-17 cases as before; the 560 random turns give the same messages and carts. `test_shop_turn.py` 468 passed, the earlier scripts 145, my new cases 82. Of four faults in the changed line three are red; the fourth has no effect, because words after the question already keep it closed.

## U7a part 2 — visitor, language, name dialog, sending clicks

**Date:** 2026-12-26 · **Reviewed:** the frozen copy of `salesperson/` against `ba5f24cb`, plan §3.2 to §3.5, §3.7 and §5.2, FR-4, FR-7, FR-8, FR-9 and their criteria, `GAL-I01-D0011`, and the server's routes at `ba5f24cb`. Not reviewed: the old chat, cart, order and profile views, which U7c replaces.

**Verdict: approve with suggestions.** No blocker and no major finding. I found no click that was lost, counted twice, or shown as something it was not. Y-1 to Y-3 are small edits, tried or measured below. Y-4 is a decision for U7c.

CPG: considered, not relevant — no graph covers `salesperson/`.

### Minor

- **Y-1 — "Try again" and "Close message" lose the keyboard position** (run, Chromium). Three buttons disappear when pressed and the focus falls to the document body: "Try again" under "Add to cart" (`BuyForm.tsx`), and "Try again" and "Close message" at the language menu (`LanguageMenu.tsx`). A keyboard or screen-reader user starts again at the top of the page. This is P-2's fault in new places. *Fix, tried:* focus the "Add to cart" button, or the language menu, in the same click. My three checks fail on the delivered code and pass with it.
- **Y-2 — On a phone the correction of a typed quantity can stay unseen** (run at 320 to 390 px, with the keyboard imitated by a screen 290 px lower). After "50" and a tap on "Add to cart", the focus goes back to the field, so the keyboard stays open. The note stands below the button: at 320x568 it is wholly behind the keyboard, at 360x740 only its first two lines show, partly under the chat button. The visitor sees "20" and a button that seems to have done nothing. At 390x844 it is visible. *Suggestion, not tried:* show this one note between the field and the button, still in a `role="status"` part that is always there.
- **Y-3 — A late `401` of the old visitor ends the new visitor's session** (run, component test). `useErrorEffects` clears whatever is stored, not the credential that was refused. Case: a language change hangs, the presenter resets everyone, the visitor gives a name again, then the old request answers `401`. The new visitor loses name and cart and lands on the front page. The same happens when a tab has missed the other tab's change; how often a browser does that I could not show. It is rare, because the answer must take longer than typing a name. *Fix, tried:* `clearParticipant(refusedId)` keeps a stored session with another id and shows that one, without going to the front page.
- **Y-4 — Reading the whole chat every 2 s stops being cheap at about 100 messages each** (run on the real server, 50 visitors, messages of 190 characters). No page does it yet; U7c will. The machine was heavily loaded, so only the comparison counts:

  | Messages per visitor | Whole chat, median / p95 | As before (oldest 50) |
  |---|---|---|
  | 40 | 41 / 86 ms | 35 / 59 ms |
  | 100 | 95 / 149 ms | not measured |
  | 120 | 3.3 / 6.9 s | not measured |
  | 205 | 3.3 / 6.7 s | 76 / 153 ms |

  I expect a demo visitor to stay below 60 messages; then it is acceptable as it is. I did not look for the cause of the jump. *Suggestion, not tried:* only the opener is ever rewritten, and only before the visitor's first message. So read the whole chat while `languageLocked` is false, once more when it turns true or `visit` changes, and after that only messages newer than the last one minus 1 ms. U8's load test should use long chats.

### Nits

- **Y-5 — Two messages of the language menu outlive their reason** (run). "Fixed since your first chat message, until you reset your session" stays after the reset. A failure that was hidden because the change had arrived after all comes back when another tab picks another language. *Fix, tried:* end the failed attempt in both cases (`change.reset()`).
- **Y-6 — "Nothing was added to your cart" stays on a product until the next click on it** (read), also after leaving the page and coming back much later. Forget `refused` and `check-quantity` when the visitor leaves the page.
- **Y-7 — Closing the dialog while the name is on its way** (run). Opened again, it shows an empty name field and "One moment…". A language chosen in that same moment is turned back to the one sent with the name. Both need less than a second of bad luck.
- **Y-8 — Plan §3.7 still says clicks use TanStack's `scope`.** One line for the plan's owner.

The tried edits for Y-1, Y-3 and Y-5 are in `scratch/u7a2-review2/fix.diff`. With them the 243 tests of the touched folders pass.

### Answers to the questions

**1. Clicks.** Sound.
- *Random visits* (run): 500 visits with two tabs each, about 4,800 clicks, with answers lost before and after counting, `500`, `503`, `504`, answers later than the limits, "Try again", resets by this tab and by others. For every click I compared what the page made of it with what the shop had counted. None was taken as counted when it was not, called "not added" while in the current cart, counted in another conversation, sent under a second `opId`, or left hanging. Both tabs ended with the true cart. Two planted faults turned this test red.
- *Real server* (run): the author's seven live tests pass, among them a lost answer and a click that meets a reset.
- *Reload with clicks waiting* (read): waiting clicks are gone, without a word. The one on its way may count. The page then shows the true cart, so nothing false is said. The plan does not ask for more.
- *A reset that fails* (read): the dropped clicks stay dropped, as the plan says, and the cart is read again.
- *Own queue instead of `scope`:* the reason holds. TanStack's `retryer.ts` waits for the window's focus before each repeat (read), and there is no public way to withdraw a waiting mutation. Nothing is lost by it.
- *Time:* clicks on other products wait behind one that is being repeated, up to 30 s each. That follows from the plan.

**2. An old poll.** No. The cart and the language cancel a poll on its way; a reset starts it anew. The reverse exists: a click answered late can hide what the agent added meanwhile, until the next poll. Run: the cart went 2, 1, 2 within two seconds.

**3. The waiting action.** It runs once, with the new credential, and never after closing (run, also with two real tabs that gave a name at the same moment). If the `401` comes while it runs, the click is refused, the session ends, and the visitor lands on the front page in English. That is what the plan asks, but no message says why.

**4. `GAL-I01-D0011`.** All three faults are gone in the dialog (run): every failure, being offline included, shows one message and can be tried again, and the language shown is the one sent. The old `JoinScreen` remains until U7c deletes it; then the backlog item can be closed.

**5. Language.** Page and server do not differ for longer than one poll in any of the cases asked (run or traced), with two exceptions: while `/state` cannot be read, and in a tab in the background, which does not poll and catches up when it is looked at. Before a name, each tab has its own language; the name's tab wins.

**6. Paging.** Right at 199, 200, 201 and 260 messages (the same requests, sent to the real server), and with messages of the same millisecond at a page end (the author's tests, and the server sorts by time and id). It would miss messages only if 200 had the same millisecond. Cost: Y-4.

**7. The unused visitor.** It shows: the presenter's list has the name twice, until "Reset everyone" (run). There is no limit on visitors, so nothing else happens. The same follows from a name whose answer was lost and is given again. Harmless; the presenter should know it.

**8. The typed quantity.** Good, and better than my proposal: nothing is sent that the visitor has not seen. The focus on the field reads out the new number, and the note is announced after it. Y-2 is the one gap. No screen reader was used.

**9. Dialog and menu.** Keyboard, focus on opening and closing, and names are right, apart from Y-1. The dialog with an error, and the language message, fit at 320, 360 and 390 px, with 16, 20 and 24 px font, in three languages (27 combinations, run). At 24 px on 320 the dialog scrolls inside. All texts exist in three languages and read well.

**10. The fake shop.** The author's comparison with the real server passes, and U7c can build on it. My further requests found these differences; U7c needs the first three:

| Case | Real server | Fake shop |
|---|---|---|
| checkout twice without a change, after the first message | no second message, same `msgId` | a second message |
| language changed with an opener and an emptied cart | "Tu carrito está vacío." | a cart of $0.00 |
| orders, address, replies, `lastTurn`, `queuePosition`, `visit_reset` on a message | exist | missing |
| unknown `transition`; NUL in a message; `since` that is no number | `422` | `404`; `200`; `200` |

### For U7c

- **`reconcilePostMessageFailure` must be fixed there** (read). It asks whether any message has the same text. A second "yes" whose sending failed then looks sent, and "yes" is what places an order. Remember the visitor's `msgId`s before sending; it arrived only if there is a new one with that text.
- **Sending a message offline waits in silence and goes out later** (read): `usePostMessage` and `useAdvanceOrder` lack `networkMode: 'always'`. A dropped connection gives no re-read either, and the notice would have no status to name. This is `GAL-I01-D0011` (c) again.
- Take over the clicks through `useCartClicks`. "Nothing was added" is wrong for "−" and "remove"; they need their own words.
- `useResetMine` still sets `pendingLanguageStep` and goes to the front page. Both go with the language step (plan §3.4: the visitor stays on the page).
- A checkout has no hook yet. Give it the same care: offline, `turn_in_progress`, and reading the messages after it.
- Extend the fake shop as in question 10, and its comparison with the real server with it. Decide Y-4.

### Can the tests be trusted?

Yes. The author's log shows 59 planted faults. Two stayed green at first, got a test, and are now red (read, not repeated). My random visits need no knowledge of the queue's rules and agree. Not covered by any test: Y-1 to Y-3 and Y-5.

### Runs

- Type check and build: clean. Vitest: 497 passed in 39 files.
- Playwright on my own server and bundle, one worker, 1440x900: `live-shop.spec.ts` and `visitor.spec.ts`, 14 passed. The two phone sizes and the other browser tests I read only in the author's closing runs (144 passed, 6 skipped; live 21 passed).
- Server at `ba5f24cb`, no model, database on port 6398. Left there: `ws:u7a2r2`, `reference-u7a2r2`.

### Not checked

A real phone and its keyboard, Safari, Firefox, a screen reader, a page restored from the browser's back/forward cache (Chromium loaded it anew in my attempt), the server's suite, and the cause of the jump in Y-4.

### What is solid

The conversation a click belongs to is fixed when it is made and never looked up again. What the page says about a click comes from the server's answer only. The rules are in one small class outside React, and the comparison of the fake shop with the real one is a test, not a promise.

### Open questions

None.

### Proposed REVIEW.md lines

For `salesperson/REVIEW.md`, *Always check*:

- A button that disappears when pressed (retry, close, dismiss) is pressed with the keyboard, and `document.activeElement` is then not the document body (Y-1).
- An error that ends a session is tested with an answer that arrives after another session has begun; it may end only the one whose credential was refused (Y-3).
- A message that answers a tap on a phone is checked with the keyboard open (screen about 290 px lower), at 320 and 360 px (Y-2).
- A check whether a write arrived compares ids known before it, never only the text; it is tested with the same text sent twice.

### Pass 2 — the fixes, 2026-12-26

**Reviewed:** only what changed in `salesperson/src`, `tests/e2e/visitor.spec.ts` and plan §3.7 since the copy above. **Verdict: approve with suggestions. May be committed: yes.** One new minor finding, Y-9, best fixed before U7c puts the chat's text field in place. CPG: considered, not relevant — no graph covers `salesperson/`.

**New**
- **Y-9, minor — The page can jump to the correction note when no keyboard opened** (run at 390x844). `useAboveKeyboard` takes any loss of 120 px for the keyboard for as long as the note stands. A visitor who has scrolled to the top and turns the phone lands 678 px further down; zooming in with two fingers moves the page 97 px; a keyboard opened for a field in the chat moves the page behind it 254 px. Without the note nothing moves in the three cases. It happens once per note. *Fix, tried* (`scratch/u7a2-review3/fix.diff`): do nothing if the page's width has changed, if `screen.scale > 1`, or if another element than at first has the focus. Then nothing moves in all three, and the 17 tests of `BuyForm.test.tsx` pass. It needs a test for each.

**Outcomes**
- **Y-1 — fixed** (run): the focus goes to "Add to cart" or the language menu.
- **Y-2 — fixed** (run at 320x568 and 360x740, three languages, page lowered and page covered): field, button and note are all free. The page scrolls once and does not hold the visitor's own scrolling, apart from Y-9. The chat button came back after Tab, "+", a tap on the heading, the closed name dialog and a change of page. In a low, narrow desktop window it is hidden only while the field has the focus, and Tab reaches it. If a small phone closes its keyboard but leaves the focus in the field, it stays hidden until the next tap elsewhere (read; no real phone).
- **Y-3 — fixed; my own edit was wrong** (run). With it, the author's new test ends the new visitor's session: the callback knows only the latest visitor. The new way holds for a message, a language change, a poll and a tab that missed the change (run), and for every other visitor route, because all go through the same two functions (read). The click queue ends no session itself, and joining sends no credential. The credential was in no console line, script error or page content after `401`, `404`, `409`, `422`, `500`, `503` and `504` (run), and nothing in the code writes an error object out (searched). It would appear in `JSON.stringify(error)`; whoever adds error logging must know.
- **Y-4 — open**, for U7c.
- **Y-5 — fixed** (run): the messages end for good, and a real refusal stays longer than a poll, also before the first `/state`.
- **Y-6 — fixed** (run): an answer that came while the visitor was elsewhere is still shown once. Only the development build may drop it, because it mounts everything twice (read).
- **Y-7 — first half fixed** (run). The second half, a language turned back, is accepted: page and agent agree, and the visitor can choose again.
- **Y-8 — fixed** (read).

**Clicks again:** 500 random visits on the final code, now also forgetting notes at random: no violation, and no open click was forgotten. A planted fault that forgets open clicks turned it red.

**Texts:** the shorter Spanish and Portuguese notes are correct and natural; "agregarla" and "adicioná-la" clearly mean the quantity.

**Runs:** type check and build clean; Vitest 511 passed; Playwright `visitor` and `live-shop` in three sizes: 48 passed, 2 skipped by design, 1 failed. The failure was "Reset everyone" on 1440x900: the server answered `504` while it still held about 100 visitors with up to 220 messages each from my load test (the cause is inferred). It passed in the other two sizes and four times in a row afterwards. U8 should try "Reset everyone" after its load test. Not run: the other browser tests, a real phone.

## U5b correction round — the count check

> 2026-12-27 · `analyst` · `4ae2663d` against plan §3.6 (d), FR-16, AC-18 and the method ruling

**Reviewed:** `shop_counts.py`, its use in `shop_checks.py` and `shop_turn.py`, `check_set.py`, and the tests. **Verdict: needs changes** (two blockers, one major). The check catches the recorded fault, in three languages, in digits and words, and it judges the live cart. It rejects very few correct sentences. But a wrong number beside the total escapes, and after an order the check itself tells the model that the empty cart is full.

CPG: considered, not relevant — `cpg_falkorchat` has no build date, so the source was read.

Everything was run on copies, without a model, a database or the hidden set. Scripts, sentences and outputs are in `scratch/count-review/` of the build folder. The cart in the examples is the recorded one: 4 items of 3 products.

### Blockers

- **CC-1 — A wrong count beside the total, or of an order just placed, is posted** (run: `grid.py`, `wrong.txt`). Of 110 wrong counts of these two kinds, in three languages, 71 escape. Examples: "Your total for 3 items is $289.96", "O total dos seus 3 itens é $289.96", "El total es $289.96 por 3 artículos"; after an order "I've placed your order for 3 items", "Seu pedido está confirmado: 3 itens", "Tu pedido está confirmado: 3 artículos". `_TOTAL_IS_FOR` knows a few exact orders of words, and the English order forms know "of" but not "for". Of 133 wrong sentences of all kinds, 31 escape. That Haiku writes these is inferred: they are ordinary answers to "what is my total?" and to a yes. The recorded replies hold none; their counts of the whole cart all name the cart, and all are caught. The hidden set allows no miss in 150, so it would probably fail too.
  - *Fix, tried* (`fix2/`): a count joined to an amount by *for/of/with*, *de/por/para/com* or *de/por/para/con* counts the whole cart **if that amount is the cart's or order's own subtotal or total**. Also "order for/with N" and "order is confirmed: N". Escapes fall from 71 to 31, with no rejection among my 331 correct sentences, and the 5,083 tests of the counts and checks pass. The rest are mostly questions ("Ready to check out with 3 items?") and "all 3 items ship free". The condition on the amount is needed: without it "The total for the hubs is $179.98 for 2 items" is rejected, which `test_left_alone` shows. "You ordered N" must stay out: "Pediste 2 artículos" can mean "you asked for".
  - Test it as a table over preposition × determiner (none, the, your, all) × order (count or amount first) × language × digit or word, not as a list of sentences.
- **CC-2 — After an order, a false count of the empty cart passes, and the correction dictates it** (run through `compose`: `orders.py`, `turn.py`). When the cart is empty, `_carts` compares a count of the *cart* with the latest order, and that order stays known for the rest of the visit. So "Your cart has 4 items" and "Your cart has 2 Smart Home Hub" are accepted beside an empty cart. If the model writes "Your cart has 3 items", it is told "The cart holds 4 items of 3 different products (…)". A model that obeys then writes exactly that, and it is posted. `_told` has a second slip: for a wrong "Your order has 3 items" beside a cart with 1 new item, it gives the cart's content as "The order holds 1 item". No test sees either: planted changes in both places leave all 2,939 tests green.
  - *Fix, tried* (`fix/`): a count of the cart is compared with the cart only; the 2,939 tests still pass. Not tried: the message names what it describes, "The latest order holds …" for an order, and both where the words can mean either.

### Major

- **CC-3 — "Your cart is empty. We have 15 products." is rejected** (run, three languages). After a sentence that mentions the cart, "we have", "there are", "temos", "tenemos" or "son" with a number of products is taken for a count of the cart. It also happens beside a full cart ("Your cart has 4 items. We have 15 products."). The model is told "The cart is empty. Give the right numbers"; if it repeats the sentence, that is cut. A narrower count passes ("4 products in Audio", "under $30"). This one shape accounts for all 18 rejections I found.
  - *Fix, tried* (`fix/`): in `_plain_form`, plain "products" is no count of the cart after "we have", "temos" or "tenemos", nor when the cart is empty. All 18 pass, no wrong count is newly missed, and the 2,939 tests pass.

### Minor

- **CC-4 — The quantity of one product is checked only in forms such as "2 Smart Home Hub"** (run: `recorded.py` changes the numbers in recorded sentences). These recorded forms escape with a wrong number: "the Smart Home Hub (2)", "Your cart has 2 of these hubs", "Your cart already has two of these", "2 unidades do monitor", "two laptop stands, one wireless mouse". The ruling left quantities optional, so this does not block, but AC-18 counts such an error as a fault. "Name (N)" looks safe to add, because the name is exact (not tried). For the rest, plan §3.6 (d) should say that only the reading by hand finds them.
- **CC-5 — If the only sentence is cut, the visitor may get no answer** (run). To "how many items do I have?", two wrong answers end in "I could not answer that. Could you ask it another way?", unless the agent had called `view_cart`. Showing the shop's cart there would answer the question.
- **CC-6 — The size of `shop_counts.py`** (run: `ablate.py`, `joint.py`, `joint2.py`). It has 83 patterns. Switching off any one of 55 changes nothing in my sentences or the replay. Without all 55 together, 4 more of my wrong counts escape and no correct sentence is newly rejected. On the author's own sentences they do matter: 147 of 950 wrong counts missed, 52 of 1,080 sentences wrongly rejected. Only `_BRINGS_CART` and `_LINKED_COUNT` can go with evidence that nothing is lost; with three more that looked idle (`_TOTAL_ITEMS`, `_ORDER_NOW`, `_IS_FREE`) also off, 8 tests turn red. Do not prune further before the hidden set is scored, and add no more single phrasings: CC-1 needs one general rule. `_NOT_NOW` is the part to watch, because it lists everything that is *not* a count.

### Answers to the questions

1. **The fault:** caught, also with words and in all three languages. Likely escapes: CC-1. CC-4 has likely forms, but an error in them was never recorded. Rare or unclear, and rightly left alone: "All three items are in your cart" (can be those just added), "one of each product".
2. **Correct sentences:** 331 fresh ones (English 140, Portuguese 96, Spanish 95). Rejected: 8, 5 and 5, all CC-3. The first two batches gave 5 of 255. The third looked for CC-3 on purpose, so 18 of 331 is no rate.
3. **Which cart:** the live one, read when the message is composed. This is right after a click before the answer or between the two attempts (run), after a change in the same turn (read, with its test), over several sentences, and on an empty cart without an order. It is wrong after an order (CC-2). Each further message of a turn starts afresh, so "That makes 5 items" alone in a second message is left alone (read).
4. **The message to the model:** right figures and no invitation to invent, except in CC-2 and CC-3. It is in English like those of the other two checks. On the second failure the sentence is cut and the shop's facts stay; if nothing is left, CC-5.
5. **Maintainability:** CC-6.
6. **Speed:** no catastrophic case. I timed 48 repeated units at 300, 600 and 1,185 characters: time at most quadruples when the length doubles. The worst sentence ("3 of 3 of …") takes 0.44 s of processor time on a busy machine, a reply of 60 ordinary sentences 0.13 s.
7. **Can the tests fail?** Yes: of ten faults of my own, seven turn them red. Two survive, both CC-2. The third survivor shortens the window `_NEAR` from 160 to 60 characters, and I count it as harmless.

**The merge of GAL-F0080** does not affect this check: the `shop_*` files and `check_set.py` are the same as in `4ae2663d`, and the changes in `services.py`, `app.py` and `api.py` concern health, readiness and draining (read).

### What is solid

The sum and the number of lines are kept apart, and a number is not accepted because it fits something else in the cart. The recorded sentence is the only new rejection in the replay. Conditions, offers, past carts and subsets ("two of the four items") are left alone reliably.

### Closing condition

The gate closes when all of this holds on the final files:

1. **CC-1:** a test over the axes named there. With an amount that is the cart's or order's own, every wrong count is rejected and every right one passes; with another amount, or after "if", nothing is rejected. `grid.py` prints no "RIGHT REJECTED" and misses at most 31 of 110.
2. **CC-2:** with an empty cart and an earlier order, "your cart has N items" is rejected for N = 1 to 9 in three languages, and the message says that the cart is empty. A wrong count of an order is answered with that order's lines, called the order. Putting back the old comparison, and calling every content "cart", each turn a test red.
3. **CC-3:** `run_correct.py` on `correct.txt`, `correct2.txt` and `correct3.txt` reports 0 count rejections of 331.
4. `run_wrong.py wrong.txt` misses no sentence that is caught today, the replay gives the same result, and the count, check and turn suites pass.
5. Then the hidden set is scored, once: per language no wrong count missed and at most 3 of 80 correct ones rejected.

### Proposed REVIEW.md lines

For `falkor-chat/REVIEW.md`, *Always check* (source: CC-2):

- A check that corrects the model with a figure is driven through each state in which the figure's source changes (an empty cart after an order, a new cart beside an old order). The *text* of the correction is compared with that state, not only the verdict.

### Pass 2 — the fixes, 2026-12-27

**Reviewed:** the frozen copy `scratch/count-frozen2`, without the comparison check and `check_set.py`. **Verdict: approve with suggestions.** Points 1 to 4 of the closing condition are met, and no blocker is left. **The hidden set: not on this copy, because the fix of CC-1 brought a small new false rejection (CC-7) and the set can be used only once.** With CC-7 corrected and the commands named there repeated, it may be scored without another review. CPG: considered, not relevant — as in the first pass.

**New**
- **CC-7, minor — A true sentence that gives the total and then the price of some items is rejected** (run; not rejected before the fix). "Your total is $549.94, with 3 items at $29.99 each", "O total fica em $289.96, com 2 itens por $89.99 cada um", the same in Spanish: the count is taken for the whole cart, though it has a price of its own. In the same way "Should I leave out the speaker and place the order for 3 items?" and "Should I keep just one hub and place the order for 3 items?" are rejected. Of 109 sentences written to provoke this, 9 are newly rejected; that is no rate.
  - *Fix, tried* (`count-review/pass2/fix3/`): in `_joined_to_a_sum`, a count followed by another amount ("at $29.99") is not joined to the total; `_asked_counts` also passes over a question with "leave", "skip", "keep", "just" and their translations. All nine pass; a tenth ("$289.96: 2 items at $89.99, one at …") was rejected before the fixes too. `grid.py` and `wrong.txt` give the same figures as without it, and the 5,668 tests of the counts and checks pass.
  - *Then repeat:* `run_fresh.py` on `fresh.txt`, `probe.txt` and `probe2.txt` (no new count rejection beyond that tenth), `run_correct.py` on the three old files (0), `grid.py` (at most 6 missed), `run_wrong.py wrong.txt` (at most 9), all in `count-review/pass2/`.
- **CC-8, minor, for `data-scientist` to decide — More list lines with a kind of product are rejected as wrong names** (run). Of 30 plural list lines such as "- Câmeras de ação", "- Relojes inteligentes", "- Monitores 4K" and "- Action cameras", 26 are rejected; before the new plural words it was 13. The tests want this, since such a line can be a translated product name. But it is also an ordinary answer to "what do you sell?", and after a second try the list is cut. The recorded replies used the shop's own category names, and those pass. "- Displays: a 4K monitor" is new among the rejected ones too.

**Outcomes**
- **CC-1 — fixed** (run): 6 of 110 wrong counts escape, before 71, and no right one is rejected. All six are left alone on purpose ("Quer pedir esses 3 itens?", "Pediste 3 artículos"). In `wrong.txt` 9 of 133 escape, before 31, and nothing caught before is lost. Of 37 new wrong sentences 9 escape: "O total de $289.96 cobre 3 itens", "Your order would come to $289.96 for 3 items", "Free shipping covers all 3 items", "Your order went through with 3 items" and the like. They are rarer; do not add them one by one before the set is scored.
- **CC-2 — fixed** (run): rejected for 1 to 9 items in three languages, and the message says that the cart is empty. A wrong count of an order gets the order's own content, and the cart's beside it. The old comparison put back, and the order called "cart", each turn a test red. "Your cart still has the 4 items from your order" still escapes.
- **CC-3 — fixed** (run): 0 count rejections of the 331.
- **CC-4 — fixed as far as proposed** (run): "Smart Home Hub (2)" and "x3" in a list are checked. "The Smart Home Hub (x3) is in your cart" is not. The plan states the rest.
- **CC-5 — fixed** (run through `compose`): the visitor gets the live cart, also after a click between the two attempts, and "Your cart is empty." when it is.
- **CC-6 — partly outdated:** the two idle patterns are gone; the file has 96 patterns now, for one general rule and the order forms. The advice stands: nothing more before the set is scored.

**First contact with new correct sentences** (`fresh.txt`, 40 per language on totals, amounts, orders just placed, free shipping and lists; first run, nothing corrected):

| | en | pt-BR | es |
|---|---|---|---|
| rejected by the count check | 0 of 40 | 0 of 40 | 0 of 40 |
| rejected by the name check | 0 | 0 | 0 |
| rejected by the amount check | 3 | 2 | 2 |

The seven amounts are older behavior: the first-pass copy rejects the same ones. Six give the sum after taking one hub out ("3 items for $199.97"), one the sum of "the other 2 items". The first-pass copy also rejected the three lists of the form "- Hubs: USB-C Hub 7-in-1"; they pass now.

**Speed:** unchanged, the worst sentence 0.44 s.

**Runs:** the count and check suites of the frozen copy, 5,668 passed. Not run by me: the turn suite, which needs a database; the developer's full log, on the same three source files, shows 12,363 passed. So the test of CC-5 was read, not seen to fail. Everything is in `scratch/count-review/pass2/`.

### Pass 3 — the general correction, 2026-12-27

**Reviewed:** `scratch/count-frozen3`, `shop_counts.py` with SHA-256 `d2d22ee9…54f4dc`, against the six rules and CC-1 to CC-9. **Verdict: needs changes, one line. Hidden half B on exactly this code: no**, because rule 6 lets wrong Spanish counts through that were caught before (CC-10). With only that line corrected and the commands below repeated, yes, without another review. CPG: considered, not relevant — as before.

**New**
- **CC-10, major — Rule 6 takes the Spanish number "dos" for the Portuguese "dos" ("of the")** (run). `_SPOKEN_OF_FIRST` lists "dos" among the words that name the scope. So a Spanish clause that begins with "Dos …" is left alone up to its count: "Dos de los 3 artículos de tu carrito son hubs", "Dos hubs suman $179.98 y tienes 3 artículos en el carrito" and "Dos de ellos son hubs y tu carrito tiene 3 artículos" pass with 4 items in the cart. The code before the correction rejects all three. English "Two of the 3 items" and Portuguese "Dois dos 3 itens" are still rejected.
  - *Fix, tried* (`count-review/pass3/fix/`, SHA-256 `fe2efd8e…f8bdf7`): "dos" names a scope only if the sentence is Portuguese ("carrinho", "sacola", "você", "itens", "produto", "seu"). The three are rejected again and "Dos hubs, você tem 2 no carrinho" still passes. All my other verdicts are the same: 3,952 sentences with changed numbers, the 289 correct ones below and the five commands. The 6,300 tests of counts, checks and comparisons pass.
  - *Test:* the three Spanish sentences beside their Portuguese counterparts, with right and wrong numbers.
- **CC-11, nit — One correct sentence of 289 is newly rejected** (run): "The 2 items that are in your cart because of the discount are both hubs". Rule 3 takes "because" for the end of the clause. Rare; leave it.

**New false rejections:** I wrote 289 correct sentences to strain the six rules (`f3.txt`, `f4.txt`; first contact, nothing corrected):

| | en (111) | pt-BR (89) | es (89) |
|---|---|---|---|
| count check, code before | 12 | 14 | 13 |
| count check, this code | 4 | 5 | 3 |
| all checks, this code | 8 | 7 | 5 |

The correction removes far more false rejections than it adds: lists such as "Hubs in your cart: 2" and scopes such as "In Audio, there is 1 item in your cart" now pass. These sentences aim at the weak places, so they are no estimate for the limit of 3 in 80. On the 40 ordinary ones per language of Pass 2 the count check still rejects none and the amount check 3, 2 and 2. Nearly all rejections left are older: a purpose without a category ("Para a cozinha, você tem 2 itens no carrinho: os hubs"), and Portuguese "Tirando", "Retirando" and "Colocando", which `_ADDING` lacks although it has the Spanish "quitando" and "sacando". The rest are amounts such as "Under $60, there are 2 items in your cart". They do not block half B, but they use up its margin.

**The rules against each other and against CC-1 to CC-9** (run)
- Every number in all my sentences and in the replay was changed to 7, and the verdicts of the code before and of this code compared. Of the wrong counts caught before, only the two forms of CC-10 are lost unjustly. The other differences are counts of a part, which rule 6 leaves alone on purpose. More are caught by rules 1 to 3 and 5.
- A scope that is the cart, the order or the total does not hide the count ("As for your order, it has 3 items" is rejected). An exact name before it is held to its own line.
- CC-1 to CC-7 stand: `grid.py` misses 6 of 110, `wrong.txt` 8 of 133 (before 9), `wrong2.txt` 9 of 37, the 331 old correct sentences give 0 count rejections, and an empty cart after an order is called empty.
- **CC-9 — fixed** (run): "Should I keep the address and place the order for 3 items?", "¿Dejo confirmado el pedido de 3 artículos?" and the Portuguese one are rejected; "Shall I keep one hub and place the order for 3 items?" is left alone.

**Speed and crashes:** 77 repeated units, also inside a question, and 120 random mixtures: no crash, the worst sentence 0.48 s (0.44 before).

**Before half B:** put CC-10 right, then `sh five.sh` in `count-review/pass3/` must give `five.out` again, `run_fresh.py` on `f3.txt` and `f4.txt` the two `.first.out` files, and `dos.py` must reject the sentences named above. The three suites pass. Then note the new checksum and score.

**Runs:** suites of counts, checks and comparisons on the frozen copy, 6,300 passed. Not run: the turn suite (database). The planted faults were read in the developer's log, not repeated. Everything is in `scratch/count-review/pass3/`.

## U7c part 1 — the chat panel

**Date:** 2026-12-27 · **Reviewed:** the frozen copy `scratch/u7c1-frozen/salesperson` (`9b95b01f` and what changed after it), against plan §3.3 to §3.5, §3.7, row U7c and §5.2 (AC-3, AC-9, AC-12, AC-13), the requirements, "For U7c" of U7a part 2, Y-4, Y-9 and P-1. Not reviewed: cart, order and profile pages, the reset and the old screens, which are part 2.

**Verdict: approve with suggestions.** No blocker: a second "yes" cannot place a second order. Z-1 is to be fixed before the check by hand; Z-2 to Z-5 are small and can go with it.

CPG: considered, not relevant — no graph covers `salesperson/`.

### Major

- **Z-1 — "Your message was not sent. Please send it again." stays when the message arrives after all** (run at 1440 and 390 px; `useSendMessage.ts`, `ChatStatus.tsx:25`). This is the author's open case, and it is worse than described. The late message appears in the chat, the agent answers it, and the note still stands below the answer, with the text in the field, until the visitor types. The page tells them to repeat something it shows as sent. On the real server a message sent again in that way was stored and answered twice. *Fix, tried:* while the outcome is `lost`, look at each reading for a new message of the visitor's with that text; when it is there, take the note back and empty the field. My test fails on the delivered code and passes with it.

### Minor

- **Z-2 — Two Enter in quick succession on a busy page send the message twice** (run in Chromium, 1440 and 390 px, and on the real server). `send` asks `mutation.isPending`, which is only true after the next drawing (`useSendMessage.ts:159`). If the browser delivers both key presses before that, two requests go out. The server refuses one with `409`, so one message is stored. But the page then says of the "yes" that was just carried out: "Your message was not sent, because the salesperson was still answering. Send it after the answer." It is rare: 54 double taps 40 to 120 ms apart, on a browser slowed up to 6 times, all sent once. It needs a page that stands still between the two. The author's test waits between the two Enter and cannot see it. *Fix, tried:* a `useRef` set in `send` itself and cleared in `onSettled`. Test: two `fireEvent.keyDown` in a row, one request, no note.
- **Z-3 — A chat opened on a phone held sideways does not close with Back once the phone is upright** (run: opened at 844x390, turned to 390x844, Back). The page behind changes and the chat stays over it, because it was opened without a step in the history. `ChatDockContext.tsx:53` handles only the other direction. *Fix, tried:* when the screen becomes a phone's, the chat is open and there is no entry, make one.
- **Z-4 — A reload while the page checks whether a message arrived loses it without a word** (run). After "Your message stays here. When the connection is back, the chat checks whether it arrived", a visitor who reloads finds an empty field and no note. If the message did not arrive, nothing says so. *Suggestion, not tried:* keep the text, the known ids and the `visit` in `sessionStorage` while it is on its way, and go on checking after the reload. If that is too much, keep only the text.
- **Z-5 — No test notices a chat text left in English** (planted twice, in Portuguese and in Spanish; both stayed green). AC-8 asks for this. *Fix, read against the files, not run as a test:* in `i18n/locales.test.ts`, no text under `store` may equal the English one, except `chat.toggle`, `title.page` and, in Portuguese, `nav.menu`. Today exactly these are equal.

### Nits

- **Z-6 — Who arrives is not always clear in "the chat checks whether it arrived"** (read). In Portuguese "ela" can also be the connection, and in Spanish the present tense is wrong after "Cuando vuelva". Better: "Quando a conexão voltar, o chat vai verificar se a mensagem chegou." and "Cuando vuelva la conexión, el chat comprobará si el mensaje llegó."
- **Z-7 — With the longest note and a long text, a low screen has no room** (run). At 844x390 the button "Send" ends 15 px below the screen; with a 24 px font also at 320x568 and below. While that note stands nothing can be sent, and with every other note the button fits (run at 844x390, 740x360, 667x375 and 320x568, three languages). Also: at 24 px on 320 px in English the "×" sticks out of the chat's head a little.

### Answers to the questions

**1. Exactly once.**
- *Random runs* (400, with lost and late answers, `500` to `504`, failing reads, a reset, a checkout message and the same text from another tab): each send made one request. "Not sent" was wrong only when the message came after the last reading, or, as below, together with a reset.
- *How likely is the late arrival?* Rare. It needs a request that the browser has given up on and that the shop still gets more than about 2 s later (2.6 s from the failure to the note, run). A bad mobile connection can do that: the browser stops waiting after 20 s, the phone's network layer may still deliver (inferred, not shown).
- *How harmful?* A second "yes" orders nothing: a summary authorises one order, and only while it is the agent's latest message (plan §3.2, `shop_turn.py:350`; read). A second "add one more" does add one more. The visitor sees both messages, the answer and the cart, and nothing is ordered without another "yes".
- *An id per message on the server?* **Later, not now.** Z-1 takes away most of the harm. The id would allow the page to repeat by itself. Put it in the backlog, together with the next point.
- *The conversation is not named.* `POST /messages` has no `visit`, unlike `/cart`. A "yes" typed just before this tab learns of a reset made in another tab lands in the new conversation (run); its cart is empty, so nothing is ordered, but the language is fixed. If the answer is lost too, the page says "not sent, because your session was reset" about a message that is there (seen in the random runs). Both need two actions within about 2 s. Sending `visit` along closes both and is a small change on the server.
- *Two tabs with the same text at once:* if one is lost and the other arrives, both tabs say it was sent (random runs). Harmless.
- *Old question, new amount:* if the chat cannot be read, the visitor can still answer what it showed last (run: $100 shown, $200 in the shop). In one tab the page always shows a new checkout itself, so this needs two tabs. I would leave it.
- *Reset, language change, double Enter:* sound apart from the above. While the new conversation is not here yet, nothing can be sent.

**2. Reading.** Right in every case asked (read, and the author's tests with 230 messages, equal times, a rewritten opener and a reset between two pages). The overlap of 60 s and "read whole until the language is fixed, then once more" match what the server does: it rewrites only the opener, and only before the visitor's first message. Y-4 is settled by this: a long chat is no longer read whole every 2 s.

**3. Access and layout.** Good apart from Z-3 and Z-7. 13 sizes from 320x568 to 1440x900 in three languages, with 16 and 24 px font (run): nothing wider than the screen, "Send" always visible without a note. The focus goes to the chat's heading on opening and back to the button on closing; the page behind the phone's chat cannot be reached; the log and the note area have the right roles, and old messages are not read out (read, and the author's browser tests, which I ran). Sideways at 844x390 the PC layout leaves about 130 px for the messages; usable, but the full screen would be better there. Y-9 is fixed, with a test for each case (read).

**4. Can the tests fail?** Yes, for what matters. I planted 17 other faults; 6 were caught. Of the 11 others:

| Stayed green | Judgement |
|---|---|
| English text in pt-BR, in es | Z-5 |
| wrong time under a message | add one assertion on `<time datetime>` |
| a `/state` asked before sending may overwrite the new state | add a test: for up to 2 s "No answer came" could stand under a message being answered |
| "No connection" stays although the connection is back | add a test with a shop that is at work for longer |
| the check goes on after the chat is gone | add a count of reads after `cleanup()` |
| turn and language not set at once after sending; not read again at once after an outcome or a new message (4) | only up to 2 s slower; accept |
| `401` during the check not reported as the end | no difference: the chat disappears with the session |

`testTimeout: 30_000` hides nothing. All waits end at 10 s with their own message, and the slowest of 513 tests took 8.9 s on a loaded machine. What does hide slowness is the short poll of 60 ms in `Chat.test.tsx`: a missing immediate read is made good by the next poll. The tests that set the poll to 600 s are the right answer to that.

**5. Texts.** Correct and natural in all three languages, apart from Z-6.

**6. Unused code.** None found: every export, every text of the chat and every style is used, apart from styles of the cart page that part 2 needs (searched).

**P-1, looked at again.** Good, and stricter than my proposal: the typed number is checked in the click itself, and a corrected number is shown and not sent (read). A second click right after it does send; that is Y-10, already on part 2's list.

### Closing condition

Z-1 is closed when a component test lets the message reach the shop after the note "was not sent" has appeared, and then finds the note gone, the field empty and one request; it must fail on `9b95b01f`. Z-2 is closed when two `keydown` events without a pause between them give one `POST` and no note, on the same terms. `scratch/u7c1-review/tests-z1-z2.tsx` has both tests, `fix.diff` the tried edits for Z-1 to Z-3; with them all tests of `src/chat` and `src/layout` pass.

### For part 2

- The checkout button has the same trap as Z-2: guard it in the click, not with `isPending`. The server refuses the second one with `409`, which must not show as a failure or be repeated after the first has succeeded.
- "Try again when the turn ends" (plan §3.5) must be dropped after a reset, another visitor or a change of the cart.
- After the own reset, a half-written message stays in the field. That is fine for a question; decide it on purpose.

### Runs

- Type check and build clean; Vitest 513 passed (two workers).
- `chat.spec.ts` in three sizes, one worker: 30 passed, 6 skipped by design.
- Real server at the author's copy, stub model, `ws:u7c1rev` on 6398: the two live chat tests without a reset, in three sizes, 6 passed; my late message and double Enter. Left there: `ws:u7c1rev`, `reference-u7c1rev`. No paid call.
- Read only in the author's logs: the other browser and live tests, and the 60 planted faults.

### Not checked

A real phone and its keyboard, Safari, Firefox, a screen reader, the server's suite.

### What is solid

A message is never repeated by the page, and what it says comes from the conversation and not from guesses. State is read before messages, and "lost" needs two readings. The rules sit in two small functions that can be tested alone.

### Open questions

None.

### Proposed REVIEW.md lines

For `salesperson/REVIEW.md`, *Always check*:

- A guard against sending twice is tested with two events in one task (two `fireEvent` in a row), not with typing that waits between keys; a guard that reads a library's `isPending` from the last drawing does not hold (Z-2).
- A note that says something did not happen is tested with that thing happening afterwards; the note must go (Z-1).
- A view that makes a history step only on a phone is opened wide and then made narrow, and the reverse, each followed by Back (Z-3).

## U5b correction round — the comparison check

**Date:** 2026-12-27 · **Reviewer:** `analyst` · **Verdict: needs changes** (1 blocker, 3 major, 4 minor).

CPG: considered, not relevant — `cpg_falkorchat` has no build date and is stale; the source was read.

**Scope.** `shop_comparisons.py`, its tests and the change in `check_set.py`, frozen in `scratch/compare-frozen`; the proposed `scratch/compare-check/wire.py`, applied to my own copy. Baseline: the ruling `scratch/comparison-check-ruling.md`, plan §3.6 (d), AC-18, FR-16. Not reviewed: the unfinished `shop_checks.py`, `shop_counts.py`, `shop_turn.py`. No model, database or service was used, and no hidden set opened. My files: `scratch/compare-review`. "Run" below means through `check_reply` with the wiring.

### First contact

Sentences written before each run; share rejected by the new check, or missed by it.

| Batch | English | Portuguese | Spanish |
|---|---|---|---|
| 1: correct, all kinds asked for | 4 of 46 | 5 of 45 | 7 of 45 |
| 2: correct, mostly "the only one" | 3 of 17 | 2 of 11 | 4 of 11 |
| 3 to 5: correct, aimed at PC-1 (no rate) | 22 of 32 | 11 of 19 | 10 of 19 |
| 1: untrue | missed 2 of 22 | missed 5 of 22 | missed 3 of 22 |
| 2: untrue "only", other wordings | missed 3 of 10 | missed 3 of 8 | missed 4 of 8 |

The limit is 1 of 40 per language. After a plain question ("Which product in my cart is the cheapest?", the scripted S12.6), only PC-4's "cheaper than the band" was rejected in batch 1. All recorded answers to that question pass.

### Blocker

- **PC-1 — A right answer is rejected, with a wrong correction, when the visitor asked about a part of the cart** (run, three languages, both forms). If the answer does not name the cart, the check takes the cart from the visitor's message and ignores what else that message says.
  - "What's the cheapest peripheral in my cart?" → "The cheapest is the Wireless Mouse Pro at $29.99." The model is told "Not true of the cart. The cheapest is Wireless Charging Pad." If it obeys, it calls the pad a peripheral.
  - "¿Cuál es más barata en mi carrito, la pulsera o la cámara?" → "La más barata es la pulsera." In Portuguese and Spanish this is also how one says *cheaper* of two.
  - The same after "besides the hub", "second cheapest", "for gaming", "Any peripherals under $50 in my cart?".
  - *How likely:* very, once such a question is asked: "O mais barato é …" is a recorded form of the answer. The questions are ordinary for visitors, but not in the scripts: S12.6 is plain. (Inferred.)
  - *Fix, tried.* A list of narrowing words fails: mine passed all sentences known to me, then rejected 13 of 22 new ones. Turn it round: use the visitor's message only if **every** word of it is in a short closed list of plain words (which, product, in my cart, cheapest, under, amounts, …). Otherwise the sentence itself must name the cart. First contact: 0 of 22 rejected, where the present code rejects 14. No untrue sentence of mine is newly missed, and the recorded sentence is still the only hit in the replay (731 sentences). One test turns red: "I added the hub. Which one in my cart is the cheapest?" would be left alone, which I would accept. Code: `fix3.diff`.

### Major

- **PC-2 — No test sees the wiring** (run). `test_shop_comparisons.py` builds its input itself instead of calling `check_reply`. Five faults planted in the wired copy leave its 217 tests green: the check is never called; the sentence before, the visitor's message or the tool results are not passed; `of_cart` is lost. *Fix:* in part 2, `_wrong` goes through `check_reply` and reads the `compare` faults. Add one turn test: wrong, wrong again, cut, and the cart shown if nothing is left.
- **PC-3 — Near wordings of the recorded fault are posted** (run). Missed: "the only item in your cart **that's** under $150", "o único item que **está** (fica) abaixo de $150", "el único producto que **está** (vale) …", "the only one **of your items**", "o único **dos três**". *How likely:* a little less than the recorded words, but common; the first two are plain Haiku style (inferred). For $150 no other check helps, because it is a shop rule. *Fix, tried:* these words in `_COSTS` and after `_ONLY`. Together with PC-1, misses fall from 20 to 7 of 92, with no correct sentence of 245 rejected.
- **PC-4 — Other correct sentences that name the cart are rejected** (run). *How likely:* the first group is likely after "and besides the hub?", the second is rare.
  - *A product set aside:* "Aside from (other than, not counting, leaving … aside, excluding) the hub, the cheapest item in your cart is the band", "Después **del** hub, …", "Aparte **del** hub, …". `_SUPPOSED` has "después de", which does not match "del". Test the list as word × "de", "del", "do", "da".
  - *A product that is only mentioned:* "The cheapest item in your cart is cheaper **than** the band", "… is compatible **with** the keyboard". The band is taken for the cheapest. Leave alone if than, with, que, com, con, for or para stands between the verb and the product.
  - *Fix, tried:* both, in `fix3.diff`.

### Minor

- **PC-5 — The correction forbids the right answer** (read; the effect on Haiku is inferred). To "which is the cheapest?", the model is told "The cheapest is USB-C Hub 7-in-1. Leave this comparison out." If it obeys, the question stays open. "Say that instead, or leave it out" is safe for this form: the exact sentence passes all checks (run). For "only" keep "leave out": the natural "O hub e a pulseira custam menos de $150 cada" is rejected by the amount check in Portuguese and Spanish (run). No message invites an untrue answer, apart from PC-1.
- **PC-6 — The score mixes in the amount check** (run). In an `ok-compare` row, a fault of *any* check counts as a rejection. Today's amount check already rejects "It's also the only item under $50" if the visitor did not write $50: 4 of the 136 in batch 1. One such row uses up a language's whole allowance. Before scoring, run the hidden set on the code *without* this check and note the counts only; or let `score` print rejections per check.
- **PC-7 — "It" is assumed where the answer comes later** (run). "The camera costs the most. The cheapest item in your cart is this one: the hub", or "… is still, by a wide margin, the hub", is judged as the camera. Rare. If a product follows the stop, leave alone.
- **PC-8 — `Fault`'s comments** still say that `check` is "name", "amount", "count" or "length" and `of_cart` "a wrong count" (read). Plan §3.6 (d) needs its row as well.

### Answers to the questions

1. **Correct sentences rejected:** PC-1 and PC-4. Negations, conditions, offers, the shop, orders, ties, whole lines and single questions were all left alone.
2. **"Cheapest / most expensive":** keep it, but only with PC-1 fixed. The answer to a scripted question has this form in every S12 chat, and one wrong answer fails AC-18; ten true ones do not show that errors are rare. It shares nearly all its code with "only". Dropping it does not help enough: "only" alone still rejects 9 of 39 in batch 2. If the hidden set fails on rows of this form, drop it as the ruling says, instead of adding more words; the set's 12 untrue rows per language of this form then go too, and `data-scientist` sets the new limit.
3. **Truth:** right. 6,000 random sentences over random carts, against a calculation of my own: none wrongly reported, none missed. That covers the price of one piece, ties, the limit itself and prices equal to a line. The cart is the one at posting time, as for the counts (read). A product outside the cart in a tool result makes the check step back unless the sentence names the cart; so do the figures of a query (read). "It": right except PC-7.
4. **Message:** PC-1 and PC-5.
5. **Not needed:** nothing I would remove now. Without `_SUPPOSED`, `_NOT_SAID`, `_AMONG` or `_ALSO_CALLED`, results change at once. Switching off `_LINE`, `_is_of_a_line`, `_AND_ANOTHER`, `_CHANGE` or `_ELSEWHERE` changes nothing in my 337 sentences, but the ruling or a test asks for each. With PC-1 fixed, `_CHANGE` is needed only for the sentence itself.
6. **Slow input:** none. 20 repeated units at 300, 600 and 1,200 characters: at most 18 ms, growing with the length. 60 sentences: 0.15 s with the check, 0.08 s without.
7. **Can the tests fail?** For the module, yes: 9 of 10 faults of mine turn them red; only two instead of four comparisons per sentence passes, and is harmless. For the wiring, no: PC-2.

**Runs.** On the wired copy, the comparison, set and check tests: 2,519 passed. Not run: the turn suite, because it needs a database.

### What is solid

The judging of truth, the masking of names and amounts, and the choice to leave unclear products alone. The set format states its rules completely, and its limits are tested just past each edge.

### Closing condition

1. **PC-1, PC-4:** `run.py first`, `second`, `third`, `fourth`, `fifth` in `scratch/compare-review` report 0 compare faults in the 245 correct sentences (`WIRED` names the copy to test). PC-7's two sentences, in `rew.py`, are left alone. A test crosses question (plain; category; two products; "besides"; "second"; a use) × form × language, with an answer that is true of the part and untrue of the cart: only the plain question is judged.
2. **PC-3:** the same runs miss at most 7 of the 92 untrue sentences.
3. **PC-2:** each of the five wiring faults turns a test red.
4. **PC-5, PC-6, PC-8:** done, or declined with a reason.
5. `grid.py` reports 0 and 0; `replay.py` reports only `measure-019`; the comparison, set, check, count and turn suites pass.
6. Then the hidden set is scored once: per language at most 1 of 40 correct rejected and 4 of 24 untrue missed. The sentences of this review are known to the author now, so they no longer count as evidence.

### Proposed REVIEW.md lines

For `falkor-chat/REVIEW.md`, *Always check*:

- A check that takes its scope from the visitor's message is run with questions about less than that scope (a category, a use, two named products, "besides X"), with answers true of the part only. A list of words that narrow does not close this; a closed list of plain questions does (PC-1).
- Tests of a sentence check go through the entry that production calls, so that an argument the wiring drops turns one red (PC-2).

### Pass 2 — the fixes, 2026-12-27

**Reviewed:** `scratch/compare-frozen2` (same as the working tree), with the wiring, the turn tests, CC-7 and the row in plan §3.6 (d). **Verdict: approve with suggestions.** Points 1 to 5 of the closing condition are met (the turn suite from the implementer's log), and no blocker is left. **The hidden comparison set: not on this copy.** It can be used only once, the limit is 1 correct sentence of 40, and PC-10 is a correct form that is rejected in all three languages; by note §5.3 too many of these would cost the form "cheapest". PC-9 can cost several rows on the other side. After PC-9 to PC-11 and PC-13 are fixed and the commands below repeated, it may be scored without another review. CPG: considered, not relevant — as in the first pass.

**New**

- **PC-9, major — The fix of PC-4 lets through what was caught before** (run). `_TO_PRODUCT` allows one word between article and product. So "The cheapest item in your cart is the **27-inch 4K** monitor" (or noise cancelling headphones, 4K action camera, smart home hub, 1TB portable SSD, …) is not judged any more. Of 21 usual English names 9 escape; with the first copy it was 1. Portuguese and Spanish mostly put such words after the noun and are hardly affected. *How likely:* Haiku uses such names often (inferred); a wrong "cheapest" was never recorded. *Fix, tried:* up to three words, none of them "than, as, of, to, with, for, and, or, one, that, which, your" or the like in the other languages.
- **PC-10, minor — A second comparison, of a part, is rejected if a comma follows the part** (run, three languages; also in the first copy, and missed by me then). "The cheapest item in your cart is the hub, and of the wearables, the cheapest is the band." "O mais barato é o hub e, entre os outros dois, a pulseira é a mais barata." `_AMONG` is looked for only at the start of the sentence and of the last clause. *How likely:* now and then, as an extra after a plain question. *Fix, tried:* look also in the clause that ends just before.
- **PC-11, minor — PC-1 comes back in one form of sentence** (run). To "What's the cheapest peripheral in my cart?": "The cheapest is the mouse; the only item in your cart under $25 is the charging pad." By its comment, a comparison that names the cart also covers "those after it". But all "only" forms are gone through before any "cheapest", so one *before* it is covered as well. *How likely:* rare. *Fix, tried:* go through both forms by position.
- **PC-12, minor, no change needed before scoring — Untrue ones that still pass** (run). "The hub is the cheapest **and the only item** under $150" (three languages; the most likely of these), "En tu carrito es el único …", "No seu carrinho ele é o único …", "With 1 unit in your cart, the hub is …" (this one was caught before), "The cheapest is the band, and the camera is the most expensive". Do not add them one by one.
- **PC-13, minor — No test tells the last sentence from the first** (found by the coordinator, confirmed: run). With `before = before or s.text[…]` in `check_reply`, all 269 comparison tests pass, because every test has only one sentence before. The effect is wrong both ways: after "I like the camera. The hub is small.", the true "It is the cheapest item in your cart" is rejected, and after "I like the hub. The camera is great." the untrue one is posted. *How likely:* replies of three sentences with "it" are ordinary. *Test:* those two replies, in three languages, through `check_reply` (`_wrong` already takes a `before` of two sentences); one must pass and one must be reported. Tried: both turn over with the fault. A single one of them would be enough for this fault, but not for one that joins all earlier sentences: that leaves two products and passes both, so the untrue one is needed.
- **CC-9, minor — The fix of CC-7 leaves wrong counts alone that were caught before** (run). `_LESS` contains "keep", "dej…" and "deix…" alone, so "¿Dejo confirmado el pedido de 3 artículos?", "Posso deixar confirmado o pedido de 3 itens?" and "Should I keep the address and place the order for 3 items?" pass with 4 items in the cart. The count set allows no miss, so this matters for half B. *Fix, tried:* these three words only together with "out, just, only, one, fora, fuera, só, solo, apenas, um, una".

The fixes of PC-9 to PC-11 and CC-9 are in `compare-review/pass2-fix.diff`. With them: 0 of the 245 old and 2 of the 79 new correct sentences rejected (both of the form "then" or "next, the band is the cheapest", rare); 8 of the 9 names are caught again; `grid.py`, `replay.py` and the count scripts give the same as before; the 3,751 tests of counts and comparisons pass.

**`of_cart` for every removed comparison: right, keep it.** The cart is shown only if nothing else is left to post, and it is better than "I could not answer that". It says nothing untrue, because the quantity stands beside each amount. But the amounts are those of the lines: with "5 × Gaming Mouse Pad XL: $99.95" and "1 × USB-C Hub 7-in-1: $39.99", a quick reader takes the hub for the cheapest. It takes two wrong answers and a quantity above one to get there. Showing the piece price as well would change the cart block everywhere; that is for the owner to want, not part of this check.

**The plan's row** describes the present rules, is right against the code, and replaces text instead of adding history. Growth check: passed.

**Outcomes**

- **PC-1 — fixed** (run): closed list of words; 0 of 245 rejected. One remainder: PC-11.
- **PC-2 — fixed** (run): the five wiring faults, and three more in the new code, each turn a test red. One more is PC-13. The six turn tests were read, not run by me.
- **PC-3 — fixed** (run): 5 of 92 untrue sentences missed, 7 allowed.
- **PC-4 — fixed** (run), at the price of PC-9.
- **PC-5 — fixed** (run): "Say that instead, or leave it out" for the cheapest, "Leave this comparison out" for "only".
- **PC-6 — fixed** (run): rejections are printed per check, and note §5.3 says what follows from them.
- **PC-7 — fixed** (run). "That one is the cheapest in your cart, the hub", after a sentence on the camera, is still judged as the camera; rare.
- **PC-8 — fixed** (read).
- **CC-7 — fixed** (run): its sentences pass, and removing either half turns a test red. See CC-9.
- **Answer 2 of the first pass** follows the ruling as changed: the form "cheapest" is dropped only if too many correct sentences are rejected, never for misses. I agree: a miss leaves the reply as it would be without the check.

**First contact with new correct sentences** (this copy, first run; share rejected)

| Batch | en | pt-BR | es |
|---|---|---|---|
| 6: mixed, mostly after a plain question, many with two comparisons | 1 of 20 | 1 of 12 | 1 of 12 |
| 7 and 8: aimed at the fixes (no rate) | 7 of 21 | 5 of 7 | 5 of 7 |

**Speed:** unchanged, at most 19 ms.

**Runs:** comparison, set, check and count suites, 6,054 passed. The turn suite needs a database and was not run by me; the implementer's log (12,383 passed) belongs to the same files by checksum.

**Before the set is scored,** on the final files:

1. `WIRED=<copy> run.py` with `first` to `fifth` and `eighth`: no correct sentence rejected. With `sixth` only the one with "then", with `seventh` only the one with "next".
2. `run.py seventh`: at most 4 of 25 untrue English sentences missed. `first` and `second`: at most 5 of 92.
3. `grid.py` 0 and 0; `replay.py` only `measure-019`; `cc7.py` prints at most the line with "$15 shipping".
4. Tests for PC-9 (names with one, two and three words before the noun), PC-10 (with and without the comma), PC-11 (both orders), PC-13, and CC-9 (each word with and without "out" or "only"); the five suites pass.

## U7c part 2 — cart, order, profile

**Date:** 2026-12-27 · **Reviewer:** `analyst` · **Reviewed:** the frozen copy `scratch/u7c2-frozen/salesperson` against `4f586121`: cart and checkout, order, profile with reset, removal of the old screens, and the fixes of Z-1 to Z-7. Measured against plan §3.2 to §3.5, §3.7, row U7c and §5.2 (AC-3, AC-4, AC-9, AC-12, AC-13), the requirements and `storefront_api.py`.

**Verdict: approve with suggestions.** No blocker: nothing on the page can place an order, and a checkout is safe in every case I tried. ZZ-1 and ZZ-2 are to be fixed before the check by hand.

CPG: considered, not relevant — no graph covers `salesperson/`.

### Major

- **ZZ-1 — The order page shows an address that the order was not placed with** (run on the real server; `OrderPage.tsx:32`). "Delivery address" on the order is the profile's present address. I ordered to 12 Elm Street, then gave the agent 9 Oak Avenue. The order page now said 9 Oak Avenue, while the receipt in the chat beside it said 12 Elm Street. A visitor who writes "send it to my office instead" after ordering will believe that the order was redirected. Nothing requires the address there: FR-14 and plan §3.2 add only shipping to an order, AC-9 asks for "the same information as today, plus shipping", and today's order view has no address. The receipt has the right one. *Fix, tried:* leave the address out of the order page; the profile page shows it. Only the three tests that expect it fail. The live test expects it too. The other way is to store the address with the order, which is a change on the server.
- **ZZ-2 — On a phone, the newest messages can stay hidden when the keyboard opens** (run). The browser test that the author repaired still fails: 3 of 18 runs on a busy machine, with 280 px of the list covered for the whole 15 seconds. So the list does not follow "a moment later", as the new comment says; it does not follow at all. *Cause:* a `scroll` event from an earlier move can arrive when the list is already lower but the `ResizeObserver` has not run yet. `rememberPlace` (`Transcript.tsx:36`) then concludes that the visitor has left the end. This was already so in part 1. *Fix, tried:* ignore a `scroll` event while the height differs from the one the observer saw last. A test that moves the list and lowers it in the same step leaves a gap of 447 px today and 0 with the fix, and the author's test then passes 14 of 14.

### Minor

- **ZZ-3 — "Cancel order", "shipped" and "delivered" act on the newest order, not on the one shown** (run on the real server). The page showed order 1, order 2 had just been placed, and "Cancel order" cancelled order 2. Order 1 stays placed and can no longer be reached. It needs a second order and a click within one poll (2 s). *Suggestion, not tried:* the page sends the `orderId` it shows, and the server answers `409` if that is not the current order. This belongs with the `visit` for `POST /messages` from part 1.
- **ZZ-4 — "Nothing was reset" and "Your order was not changed" can be untrue** (run). If the change was saved and the answer was a `500` or `503`, the page says so beside the status "Cancelled", or after the cart has been emptied. The new state is already there. *Fix, tried:* a new `visit` means that the reset worked, whatever the answer was; an order with the status asked for has no failure note.
- **ZZ-5 — After a reset, the chat still speaks of a message from before it** (run). "Your message was not sent. Please send it again." and its text stay in the new conversation. *Fix, tried:* drop the note when the conversation changes. I would also empty the field after the visitor's own reset, because the page says that it clears the chat.
- **ZZ-6 — A cart can be up to 20 s old without a word** (run). If the shop does not answer at all, instead of refusing, "this may be out of date" comes only when the request times out. The next click or checkout still works on the real cart. *Suggestion, not tried:* show the note when the last reading is older than three polls.
- **ZZ-7 — After ordering, the cart page says "… is no longer in your cart." for every product** (run), and nothing about the order. On a PC the visitor sees this beside the receipt. *Suggestion, not tried:* if a new order is there, say instead "Your order was placed", with a link to it.
- **ZZ-8 — 14 of my 20 planted faults stayed green** (run). Worth a test:
  - The price of an order line, or of a cart line, is taken from today's catalogue. In the tests both are always equal.
  - After a reset, "Reset my session" does nothing the second time.
  - The heading takes the focus from the chat field when the agent changes the cart, or when the order changes elsewhere (two faults; the reset's focus rule is the third).
  - Any new message takes back "was not sent" and empties the field (Z-1).
  - The date is in English in all languages, or is the date of the last change.
  - Not said or missing: "please check the quantity" on the cart page, "Loading…", "Try again" when the salesperson was busy, and the focus after "Try again" at a cart line.
  - The last one, `401` on a checkout, makes no visible difference: accept.

### Nits

- **ZZ-9 — With large letters the cart is wider than a small phone** (run with the browser's font setting): by 2 px at 20 px, by 47 px at 24 px, both at 320 px wide; the order page by 5 px. With the normal size everything fits. *Fix, tried:* one column per line when the page is narrower than `18em`.
- **ZZ-10 — Two sentences are out of date** (read). `README.md` ends with "See `AGENTS.md` for file ownership", which is gone. The root `AGENTS.md` still calls the shop "mobile-first".
- **ZZ-11 — Two more tests failed once on the busy machine.** "The header fits when the browser is set to a larger font" (1 of 6) measures right after changing the size. "Say what came of a click on another page" (`CartPage.test.tsx`) may answer the click before it was sent (inferred). Both should wait for what they need.

### Z-1 to Z-7

- **Z-1, Z-2:** fixed. The two tests of part 1 fail on `9b95b01f` and pass here (run).
- **Z-3:** fixed (the author's two browser tests, run).
- **Z-4:** fixed. The text belongs to one visitor, one conversation and one tab; it is never sent again by itself, and is gone after "reset everyone" (run). A duplicated tab only checks as well (read).
- **Z-5:** fixed (test read; the author's planted faults).
- **Z-6:** fixed (read).
- **Z-7:** fixed at 844x390, 667x375, 320x568 and 360x640 (run).

### Answers to the questions

1. **Money and orders.** All amounts are the server's; the page only works out what is missing for free shipping. A difference lasts at most one poll, apart from ZZ-6. A checkout waits for the clicks before it, is asked once for two presses, and ends with a reset, another conversation or another visitor (read, and the author's tests). If another tab has just reset, a checkout can still go into the new conversation: it then shows the new cart, and that is right (run). Only the agent places an order.
2. **Open points.** Address: ZZ-1. Newest order: ZZ-3. **"Cancel order" without a question:** acceptable. The old screen did the same, and AC-9 keeps today's functions. A slip costs the visitor the order and its cart, so a question like the one before the reset would be kinder; that is the owner's choice.
3. **Z-1, Z-2, Z-4:** above.
4. **Reset.** The visitor stays on the page. Cart, order, address, chat, waiting clicks and a waiting checkout are gone, and the language is free (run on the real server). ZZ-5 is what remains.
5. **Removal.** Nothing needed is gone: no text or style without a use, no use without a text, and the presenter page works in all three sizes (searched, run). All failure cases of the old reset test are on the profile page's test. `README.md` and `AGENTS.md` are right, apart from ZZ-10.
6. **Layout.** At 320, 360, 390, 720, 721, 1024 and 1440 px, in three languages, with a long name and address, with and without the chat: nothing sticks out or is cut off (run). The chat button covers at most 43 % of "Checkout", never its middle, and the page can always be scrolled until it is free. The focus is never lost.
7. **Tests:** ZZ-2, ZZ-8, ZZ-11.
8. **Texts.** Correct and natural in all three languages (read).
9. **Superfluous code.** None found (searched).

### Closing condition

1. **ZZ-1:** on the real server or the fake shop, an address given after an order does not appear on the order page as that order's address. The test fails on the frozen copy.
2. **ZZ-2:** a browser test moves the list by 3 px and lowers it in the same step; the newest message stays in view. It fails on the frozen copy. The author's keyboard test passes 14 of 14 while other work runs.
3. **ZZ-4, ZZ-5:** a component test each, in which the change is saved and the answer is a `503`, and in which a reset follows "was not sent".
4. **ZZ-8:** a test turns red for each of the first four points.
5. **The others:** done, put in the backlog, or declined with a reason.

`scratch/u7c2-review` has the tried edits (`fix.diff`) and my tests (`tests/`: `zzprobe` for components, `zzkbd`, `zzlive`, `zzlayout`, `zzfont` for the browser).

### Runs

- Type check clean; Vitest 531 passed.
- With the tried edits, the tests of `src/chat`, `src/pages` and `src/layout`: 192 passed, and the three that expect the address failed.
- Browser, against the fake shop, one worker, three sizes: `purchase` and `chat` 66 passed, 9 skipped by design; the other four files 129 passed, 8 skipped, 1 failed (ZZ-11).
- Real server, stub model, `ws:u7c2rev` on 6398: `live-shop.spec.ts` 42 passed, and my run for ZZ-1 and ZZ-3. Left there: `ws:u7c2rev`, `reference-u7c2rev`. No paid call.
- 20 planted faults of my own.

### Not checked

A real phone, Safari, Firefox, a screen reader, the server's suite, Haiku.

### What is solid

The checkout is one small class with one rule for each way it can end, tested without a page. The click queue and the checkout end together with the conversation. The cart and order pages do not calculate anything that the server has calculated.

### Open questions

- For the owner: should "Cancel order" ask first?

### Proposed REVIEW.md lines

For `salesperson/REVIEW.md`, *Always check*:

- A browser test that is repaired by waiting is run at least 15 times on a busy machine; a value that never arrives is a fault of the page, not of the test (ZZ-2).
- A page that shows a fact of a past event (an order's price, address, date) is tested with the present value changed afterwards (ZZ-1, ZZ-8).

### Pass 2 — the fixes, and the question before cancelling, 2026-12-27

**Reviewed:** (A) the uncommitted unit in `scratch/u7c4-frozen` against `38fc5316`: `orderId` in `POST /order/advance`, the query `advance_current_order`, the question in `CancelOrder.tsx`; (B) the fixes of ZZ-1, 2 and 4 to 11 in `32c1f65b`.

**Verdict: approve with suggestions.** No blocker, no major. The question never cancels another order than the one it names, and never cancels twice, when page and server are of the same age. ZZ-12 to ZZ-14 are worth fixing before the check by hand.

CPG: considered, not relevant — `cpg_falkorchat` is stale and no graph covers `salesperson/`.

**Earlier findings**

- ZZ-1: fixed. The page has no address; the browser test and the live test pass (run).
- ZZ-2: fixed. The four browser tests of the list, 15 times each on a busy machine: 60 of 60 (run). See ZZ-17 for the width.
- ZZ-3: fixed by A (run, on the real server too).
- ZZ-4: fixed (test run; my planted faults B9 to B11 are caught).
- ZZ-5: fixed; the field is emptied only after this tab's own reset (run). One rare exception in ZZ-18.
- ZZ-6: fixed; not said during loading or in a background tab (run).
- ZZ-7: fixed, apart from ZZ-15.
- ZZ-8: the first four points each have a test (author's planted faults, log read). A new gap: ZZ-13.
- ZZ-9: fixed at 320, 360 and 390 px with 20 and 24 px letters, now also with the question open (run).
- ZZ-10: `README.md` fixed. The root `AGENTS.md` still says "mobile-first"; that belongs to U10.
- ZZ-11: fixed (read; the whole Vitest run is green).

The closing condition of pass 1 is met.

**Answers on the question before cancelling**

- **Check and write:** they cannot be separated. One query finds the newest order, compares number and status, and writes. 150 rounds of six changes and a new order at the same moment: at most one of "cancelled" and "shipped" took effect, the new order was never touched, and every answer fitted the stored status (run).
- **Other visitors:** nothing is revealed. An unknown order, somebody else's and an older own one get the same answer; `404` says only that the asking visitor has no order (run).
- **No, Escape, leaving:** nothing is sent (run). Double and triple clicks on "Cancel order" cancel nothing (run, three sizes, three languages).
- **Keyboard and focus:** right in every way out (run). Escape at the question leaves an open chat open.
- **Texts:** correct in all three languages (read), apart from ZZ-16.
- **The removed query:** what it protected is now in the write, and its tests have successors. Each of my faults in that part is caught, or changes nothing a visitor can see. `advance_order`, which asks for no owner, is no longer reached from the shop.
- **Live spec:** `QUERIES.md` §18.9 and `SERVER.md` §1.4 ("No route accepts a client-supplied … `orderId`") are now out of date. U10 lists both sections.

**New findings**

Minor

- **ZZ-12 — On a phone, the answers can open below the screen** (run). If "Cancel order" is at the foot of the screen, one press shows 68 to 91 % of the question and neither button, at 360 and 390 px in all three languages. Nothing says that there is more. *Do not simply scroll the question into view:* I tried it, and the second press of a double tap then lands on "Yes" and cancels the order, 6 of 6. *Fix, tried:* scroll it into view 0.7 s later. All of it is then visible, 12 of 12, no double tap cancels, and the 47 tests of the page pass (`scratch/u7c4-review/fix-scroll.diff`). `ResetSession.tsx` opens its question in the same way (read).
- **ZZ-13 — Two planted faults stay green** (run).
  - `CartPage.tsx:74`: with `missing = fewer`, every press on "−" says "… is no longer in your cart." All 596 Vitest tests pass. The browser test presses "−" too, but does not look at the note (read).
  - After "There is a newer order", a second "Yes" that sends the number of the first order again passes the page's own tests. Only the live test cancels the second order.
- **ZZ-14 — A new page on a server that was not restarted cancels the newer order without a word** (run with the server of `38fc5316`). The page asks about order 1; the old server ignores `orderId`, cancels order 2, and the page shows "Cancelled". This can happen because the server reads the built page from the disk: a new build is live at once, the new route only after a restart. *Suggestion:* say in the README's build section that the server is restarted with every build. The other way round is safe: an old open page gets `422` and says "Your order was not changed. Please try again." That is true, but trying again helps only after a reload. Accept.

Nits

- **ZZ-15 — "Your order was placed." can come late** (run). If the visitor puts the same product back within one poll after ordering, nothing is said then; when they remove it later, the page says "Your order was placed." instead of "… is no longer in your cart."
- **ZZ-16 — "There is a newer order by now, so nothing was changed." stands beside that newer order** (run). It reads as if there were another one still. It also stays while the next question is open, and beside a third order. *Suggestion:* "A newer order had been placed, so nothing was changed. You see the newer one here."; drop it when the next question opens.
- **ZZ-17 — The cause of ZZ-2 is still there for the width** (run). A small move and a narrower list in the same step lose the end of the list. I could only do this artificially: 120 real changes of the window size, turning included, lost nothing. Accept.
- **ZZ-18 — Two rare cases without a word** (run). After leaving the order page while the cancelling is on its way and coming back, a second "Yes" does nothing until the first is answered (20 s at most). And if a reset failed in this tab, a reset in another tab within some minutes empties this tab's chat field. Accept.
- **ZZ-19 — `store-pages.spec.ts:265` is the test's fault, not the page's.** On the PC size the filtered page is 909 px high in a window of 900 px. Only 9 px can be scrolled, and the test asks for more than 0. In my 127 runs at that size the place was always 9, and in the 12 that I traced the page itself never scrolled; at 700 px high the place stayed at 60, 45 of 45 (run). What takes the last 9 px away now and then I could not reproduce. *Fix:* give this test a window 700 px high and expect the place to stay at 60.
- **ZZ-20 — `salesperson/src/testing/x`** is an empty stray file in the working tree. Do not commit it.

**Closing condition**

1. **ZZ-12:** a browser test on both phone sizes with the button at the foot of the screen: after one press both answers are visible, and a double tap leaves the order placed.
2. **ZZ-13:** each of the two faults turns a Vitest test red.
3. **ZZ-14:** the sentence is in the README, and in the steps of the unit that puts the shop into use.
4. **The nits:** done or declined.

**Runs.** Type check clean; Vitest 596 passed. Server tests of the API, storefront, services, repository and query copies on 6398: 1,164 passed. Browser against the fake shop: `purchase` 34 passed, 2 skipped by design; the list tests as above. Real server with the stub model: the comparison with the fake shop and the order, checkout and cancelling tests, 12 passed. 29 planted faults of my own: 20 caught; the two of ZZ-13; of the other seven, two change the query and are for the query-copy test (one run, caught), and five change nothing a visitor can see (read). Left on 6398: `ws:u7c4rev`, `reference-u7c4rev`. No paid call. Probes: `scratch/u7c4-review/probes`.

**Not checked.** `test_queries.sh` (the author's log: 568 of 568), the rest of the live and browser suites, a real phone, Safari, Firefox, a screen reader.

**Proposed REVIEW.md lines**, for `salesperson/REVIEW.md`, *Always check*:

- Where a press replaces a button by a question, press twice quickly with the button at the foot of a phone screen, also after any change that scrolls or moves the question: the second press must not land on the answer that acts (ZZ-12).
- When a route gets a new required field, run the new page against the previous server and the old page against the new one, and read what each page says (ZZ-14).

### Pass 3 — the fixes of the question, 2026-12-28

**Reviewed:** the uncommitted diff in `scratch/u7c5-frozen`; `src/` and `tests/` are identical in the working tree. **Verdict: approve with suggestions.** No blocker, no major. An ordinary double press, a held mouse button and a held Enter change nothing. ZZ-21 is worth fixing before the check by hand.

CPG: considered, not relevant — no graph covers `salesperson/`.

- ZZ-12: fixed as its closing condition asks (run). At 1440, 360, 390 and 320 px, upright and sideways, also with 24 px letters, one press shows the question and both answers, except on screens 420 px high with 20 px letters. ZZ-21 and ZZ-22 are what is left.
- ZZ-13: fixed; both faults turn a Vitest test red (run).
- ZZ-14: the README sentence is there and true (read). The step for the unit that puts the shop into use is **still missing**: the plan names no restart with the new build.
- ZZ-16: fixed; the texts are true in all three languages, and the message goes when the next question opens (run).
- ZZ-19: fixed (the test run once per size). ZZ-15, 17, 18: unchanged, as accepted or optional. ZZ-20: not in the frozen copy; still not to be committed.

**New findings**

- **ZZ-21 (minor) — On a phone, a second tap that begins too early can still cancel or reset** (run at 360 and 390 px). It happens if the finger lifts after the 0.7 s (down at 0.6 s, up at 0.85 s), or if the page was busy for 0.9 s after the first tap, even with a quick double tap. "Yes" must lie under the finger: "Cancel order" 30 to 80 px or more above the foot, "Reset my session" at the foot at 390 px. The mouse is safe; the CSS comment "not even the end of a press that began too early is an answer" is false for touch, and the test holds only the mouse. *Fix, tried:* `scratch/u7c5-review/fix-press.diff`, in `useQuestion.ts` only: a press counts from its beginning, by the event's own time. All these cases then change nothing; later presses and Enter still count; 600 Vitest and 61 `purchase` tests pass. Those tests do not cover it: add the held tap and the busy page, with the button 60 px above the foot.
- **ZZ-22 (nit) — A slow second press, from about 0.75 s on, does answer "Yes"** where "Yes" lies under the finger (run). Both answers are on the screen by then, and any waiting time has such an end. Accept. "Start over" could put "Cancel" first, as the order page does with "No".
- **ZZ-23 (minor) — Two planted faults stay green** (run; the other 11 are caught). (a) Without `clearTimeout`, a question closed and opened again takes answers too early. (b) "Yes, reset" without its own check: the test counts the resets before the request is out. *Fix, tried:* open, wait 300 of 500 ms, Escape, open, wait 300 ms, still off; and wait 100 ms before counting. Both then turn red.
- **ZZ-24 (nit) — After a double press the focus can be on `main`** (run). Escape then no longer closes the question, and Tab starts at the top of the page. Before, only a press beside the answers did this; now one on them does too. Accept or keep the focus on the question.

**Answers.** The answers never stay off: the timer starts with each question, also after a new order. An early Enter on an answer does nothing, but keeps the focus, and the button is grey and `aria-disabled` (run). A real screen reader was not tried.

**Closing condition:** ZZ-21 and ZZ-23 fixed with their tests, or declined by name; the restart is a step of the unit that puts the shop into use. **Runs:** type check clean, Vitest 600 passed; `purchase` and `store-pages` 106 passed, 5 skipped. Probes: `scratch/u7c5-review/probes`. Not run: the live tests, Safari, Firefox, a real phone.

**Closing check, 2026-12-28** (`scratch/u7c6-frozen`): **the code meets the closing condition; the restart step is still missing from the plan** (U8 or U10, no hit in `docs/plans/cyber-storefront*.md`). It blocks no commit, only the putting into use.
- ZZ-21: fixed (run). Held taps, busy pages and held mouse presses answer nothing at 360 and 390 px; the next press counts. The false CSS comment is gone.
- ZZ-23: fixed; both faults turn a test red, and so do three of my own in the new code (run).
- ZZ-24: fixed for a press on the question; a second tap just beside it still moves the focus to `main`. Accepted.
- **The two differences are right** (run). Two fingers, a press that starts beside or before the question and ends on "Yes", and an early press dragged away or turned into a scroll: none answers, and the next press or Space counts. One harmless rest: after an early press dragged away, the first click of a screen reader that sends no press is ignored, the second counts.
- Runs: type check clean, Vitest 602, `purchase` 69 passed and 6 skipped. Not run: a real phone, Safari, Firefox, a screen reader. Probes: `scratch/u7c6-review/probes`.

## Exact names in product lists

**Date:** 2026-12-27 · **Reviewer:** `analyst` · **Reviewed:** the frozen copy `scratch/names-frozen` against its HEAD `0ae45cf3`: the prompt sentence, the name check's message, `shop_selections.py` with its wiring, two rehearsal lines. Measured against FR-16, note §3.1 and plan §3.6 (d), row Name (4).

**Verdict: needs changes** (1 blocker, 4 minor). Only EN-1 must be fixed before the paid trial.

CPG: considered, not relevant — `cpg_falkorchat` is stale; the source was read.

### First contact

All sentences went through `check_reply`, with and without a selection turn. My files: `scratch/names-review`.

| Set | en | pt-BR | es |
|---|---|---|---|
| Correct, written before I saw the code: rejected by the new check | 0 of 48 | 0 of 48 | 0 of 48 |
| Correct, written afterwards against the code (no rate) | 7 of 21 | 7 of 21 | 7 of 21 |
| Wrong answers to S7.1, S9.1 and S9.3: missed | 15 of 22 | 15 of 22 | 14 of 22 |

In row 1, "We only have one keyboard" is rejected too, but only after "What do you have …?", where the note calls it N.

### Blocker

- **EN-1 — The plainest answer to a scripted line is posted** (run in three languages; in Portuguese also through a whole turn). S7.1 asks "Do you have any periféricos?". "Yes! We have four peripherals: a mouse pad, a wireless mouse, a webcam and a mechanical keyboard" gets no fault. The check knows a number only before *option*, *product*, *model* or *item*. So it also misses "We have four in that category: a …", "We have three: a …" and "There are four: a …". Of 160 sentences built as announcer × number × category or place, it catches **none**.
  - *Same gap, opened by the new message:* it tells the model to speak of "these". "These are a speaker and a pair of headphones" ("São uma caixa de som e …", "Son un parlante y …") then passes as the rewrite.
  - *Weight:* the prompt is the first defence, but this check exists for its failures, and one such reply fails U6.
  - *Fix, tried:* `scratch/names-review/fix3.diff`, two patterns. (a) The shop has or found …, then a colon, then two or more everyday products, the first with an article. After "there are", "são" and "son", only a number may stand there, with a category noun or a place. (b) "These are", "São" or "Son" at the start of a sentence or after a comma, then two or more such products.
  - *Result:* 160 of 160 caught; my misses fall to 10, 11 and 10 of 22. No further correct sentence is rejected: none of my 207, of the author's 203 right ones, or in the replay. The labelled 1,604 give the same one change as before. The 2,595 selection and check tests pass.
  - *Which sentence decides:* a wider version of (a) rejected "There are two good ways to go: a stand if …, or a speaker if …", and "são" in mid-sentence rejected "Os produtos com bateria são o mouse e o relógio". The author's tests hold only the second; add the first.

### Minor, not needed before the trial

- **EN-2 — A few correct sentences of advice are rejected** (run). After "I found three options": "For travel, the first is a good mouse" (one product, so no list). Also "The only option for calls is the webcam", "You can choose between a stand and a speaker, depending on what he likes", and "The two products do different jobs. One is a speaker …, the other …", although plan §3.6 (d) says comparisons are left alone. None came up in my first set or in the replay. Cost: one more call. Leave them; narrowing the ordinal form would lose the recorded English fault.
- **EN-3 — Known gaps that remain** (run): "Our peripherals include a …", "Under $50 you can get a …", "The Audio category has a …", "We have four: mouse pad, mouse, …" without articles, and any sentence that ends in a question or also has an exact name. Do not add words for them now. If the trial shows one, that is a fault for the trial's rule, not for another list.
- **EN-4 — A lookup that finds nothing is no selection** (run). `lookup_product_fact` then returns the catalogue, and "No drones, but we have two options: a camera and a webcam" is posted, with no shop list above it. No scripted list question goes this way. Later: count that answer as a selection.
- **EN-5 — One planted fault survives** (run): forgetting an announced number after a sentence about the cart (`announced_after`, the return after `other`). The other ten turned the tests red. Add one case: "Two products are under $210. I can put one in your cart. The first is a speaker."

### Answers to the questions

1. **Prompt.** No conflict found (read). The exception names only the *names*; prices stay under "do not repeat them". It does invite repeating the whole list with exact names, prices too: allowed and checked, only longer. How often Haiku does it, only the trial shows.
2. **Message.** Exact names, with or without prices, pass on the second attempt (run). The one way into another fault is "these are a …", closed by EN-1 (b).
3. **Several faults in one reply.** Capitalised name, everyday list and wrong amount together: four lines that agree, one rewrite, then the sentence goes (run). None offers an ordinary word.
4. **What is left after removal** (run). Never an empty message: the shop's list stands. "The first is easy to carry, the second is for home" still reads well under that list. Only after two faulty texts can "It runs 12 hours." be left without its product. That is how every check cuts; no change.
5. **Where a selection begins.** Right: a list, a query that names products, or two products looked up and not changed. A lookup for an add, a cart view and an order do not count. A filter used only to add does, but "I added …" and cart sentences pass (run).
6. **Turns without a selection.** Nothing changes: faults and messages of my sentences and of the three labelled sets are identical to the code before, and so are the faults in the replay (run).
7. **Rehearsal lines.** They disturb nothing in §6.1 (read, and the stub, chain and dry-run tests pass). Each is used up in attempt 1; the re-run gets the right words. The tally counts rewrites over all attempts, so both cases show. The other S9.3 case is Portuguese.
8. **Replay.** Confirmed: 764 sentences, 207 turns, 4 differences, all four of the recorded N sentences.

### Closing condition

The unit is final if, on the next frozen copy, `scratch/names-review/grid.py` prints "not caught 0 of 160"; `run.py` and `g2.py` print no `REJ` line that they do not print today; `replay.py` gives the same four differences; and the grid and "There are two good ways to go: …" are in the unit's own tests. A new wording found later does not reopen it.

**Runs.** Unit tests of selections, checks, comparisons, turns and scaffold: 3,406 passed. Stub, reading chain and dry run: 37 passed. The turn tests used only port 6397. Not run: the full server suite and the rehearsal itself.

**Proposed REVIEW.md lines**, for `falkor-chat/REVIEW.md`, *Always check* (source: EN-1):

- A check of closed word forms on the agent's sentences is first fed the plainest wrong answer to every scripted line it is meant for, in each language, with the nouns of that line's own question. A set of the author's sentences is a bound.

### Pass 2 — the fixes, 2026-12-28

**Reviewed:** `scratch/names-frozen2`. **Verdict: approve with one small change** (EN-6). The closing condition is met as written, and no wrong answer gets through because of the change.

- **EN-1** fixed: the grid gives 0 of 160 not caught, `run.py` and `g2.py` print no new `REJ` line, the replay gives the same four differences, and the grid and "two good ways" are in the tests. **EN-5** fixed: the case is there. **EN-2 to EN-4** unchanged, now named in plan §3.6 (d), except the sentences that end in a question or hold an exact name, which it lists as left alone.
- **EN-6 — major, new: ordinary comparisons of two products are rejected** (run). It comes from my own proposal: after "these are", "são" or "son", free words may stand before the colon; "they are" now widens it. Rejected: "They are quite different: the speaker fills a room, the headphones block noise", "São diferentes: a caixa de som tem 10 W, o fone cancela o ruído", "Las dos son buenas: la cámara web para llamadas, la cámara de acción para viajes". That is 10 of 21 sentences aimed at this form, and also a list under "These are the main points:". Two products looked up for a comparison are a selection, so this is where it happens. Cost: one more call; if repeated, the comparison is deleted. It cannot fail a run.
  - *Fix, tried:* `scratch/names-review/fix4.diff`. After "these are", only "our" or "the" plus a category name may stand before the colon. None of the 21 is rejected, nor the list; the grid, my misses, the replay and the 2,793 selection and check tests stay the same.
  - *Deciding tests to add:* the three sentences above, not rejected; "These are our peripherals: a mouse and a webcam" is in the grid already.

**The five changes.** (1) Category noun after the number: right, no wrong rejection. "Vestíveis" changes no verdict of the older checks on 1,694 sentences; "- Vestíveis" and "Vestíveis: Smartwatch Series 5 …" pass. (2) No number in the free words: right, falls away with EN-6. (3) Plural kinds: right. (4) "They are": right before products. "I added both. They are a mouse and a webcam" is rejected only if the turn also searched; rare, leave it. (5) List lines: right after EN-6. The new gap "We have four peripherals. The first is a mouse" can stay.

**To close:** apply the diff with the three tests; `cmpx.py` then prints no `REJ`, and the closing condition holds as before. No third review is needed if the author shows both outputs.

## Categories by the names of the pages

**Date:** 2026-12-28 · **Reviewer:** `analyst` · **Reviewed:** the frozen copy `scratch/cat-frozen` against its HEAD: `filter_products`, `category_labels`, `normalize_label` and their tests. Measured against `scratch/trial6-settlement.md` (c), plan §3.6 and note §3.

**Verdict: approve with one small change** (CT-1 and CT-2, one sentence of text, before the paid turns). The program part is right; no correct call behaves differently. "Run" means executed on port 6398.

CPG: considered, not relevant — `cpg_falkorchat` is stale; the source was read.

### Major

- **CT-1 — The new hint asks for a second call and does not say to keep the filters.** "Quais relógios vocês têm até $100?": the first call has `maxPrice`, the hint says "call filter_products again with it". A second call with the category alone puts "Smartwatch Series 5: $249.99" into the shop's list, and no check sees it (run, scripted). Whether Haiku drops the limit is not known; before, no miss asked for a second search. *Fix:* "… again with it, and with the same price limits and badge as before, before you answer".

### Minor

- **CT-2 — No way out when nothing fits** (read). For "drones" the finding says "this does not mean that the shop lacks it", and the hint covers a fitting category and a named product only. A true "no" can become "I could not search for drones, but we may have them"; that sentence is posted (run). *Fix, after the product clause:* "if neither list has what the customer means, the shop does not sell it". That is true: the second list holds every product, and it denies nothing that is on a list.
- **CT-3 — `query_graph_data` still answers with the old sentence** (read): "no catalog category or product has that exact name", with English names only. Its hint does send the agent to `filter_products`, which now finds labels. Leave it; look at it in batch 1.
- **CT-4 — Plan §3.6 does not state the new behaviour.** Add a clause to its `filter_products` bullet. The author already names the two live-spec places for the close.
- **Nits.** On an empty catalogue "these are all the shop's categories" stands over an empty list; `query_graph_data` guards against that. The test for blanks has none inside a label. If two categories ever shared a label, the first by name would win silently; the content test forbids it within a language, not across languages.

### Answers to the questions

1. **Ordinary calls.** Unchanged. The stored English name is tried first and wins; labels are read only after a miss. Price and badge hold after a label (run; dropping any one turns tests red). A blank category still means none. A number or a list raises the same error as before.
2. **Is the text true?** Yes, also with a price limit; a label emptied by a limit gives "no matching products found". In a language without labels only the English names come.
3. **Something worse?** *Loop:* every name on the list gives products when sent back (run), and the turn ends after 8 steps in any case. Eight misses in a row post nothing, as before. *Wrong product:* "webcam" is the one word that fits a wrong category; Cameras has only the action camera, and the hint names categories first. The full product list is still there. *Talk about searching:* "the search word is not written like …" would be posted unchecked (run). *Everyday names after a miss:* unchecked as before (EN-4), but a second search now switches the check on. *Labels in replies:* 640 sentences with labels or English names, plain, bold, quoted and in lists: none rejected (run).
4. **Cost.** A miss has about 2,000 characters instead of 1,400: some 150 tokens per later call, plus one more call, together well under US$0.001. 38 ms instead of 8. Two of the 8 steps instead of one, so an add with a rewrite still fits.
5. **Language.** Right. Only the storefront sets it, also for older versions there, and it helps them too. Other channels get the old answer, byte for byte.
6. **Re-seeding.** The seed is one query that changes in place, so no read sees half of it. Several reads may see old and new; the worst result is one more miss.
7. **`normalize_label`** is in the right place, beside `normalize_name`. No stored value is compared with it.

**Planted faults** (14, none from the author's list): 8 turned tests red. Of the 6 others, 5 change nothing on today's data and configuration (compatibility letters, `casefold` against `lower`, a category turned into text, first or last label of a category, fixed languages) and one is the nit on blanks.

**In the paid turns, look at:** a category with a price limit (kept?); a kind of goods that the shop lacks (a plain "no"?); "webcam" and a camera for calls; whether "search word" or an English category name reaches a Portuguese or Spanish visitor; the number of calls after a miss; S7.1, S9.3, S9.4.

**Closing condition.** The hint has both clauses, the test that spells it out has them too, and the three test files pass. In my copy, exactly the 12 cases of that test turned red with the new text. No further review is needed.

**Runs.** `test_shop_tools`, `test_tools`, `test_shop_turn`: 783 passed. Not run: the full suite.

**Proposed REVIEW.md line**, for `falkor-chat/REVIEW.md`, *Always check* (source: CT-1, CT-2): A tool result that asks the model to call a tool again says which arguments of the first call to keep, and what holds when nothing it offers fits.

## Note after 15 seconds and end messages in the chat

**Date:** 2026-12-28 · **Reviewer:** `analyst` · **Reviewed:** the uncommitted change in `salesperson/` (without `src/testing/x`) and the Chat point of plan §3.7, against `4790fdfb`. Measured against FR-3 and AC-3. The server change is not reviewed here; its code was read and run only where the page depends on it.

**Verdict: needs changes** (2 major, 4 minor). The 15 seconds and the normal course are right. In two orders of events "No answer came" stands there while the agent is at work, and some failed turns end without a word. "Run" means executed in a copy.

CPG: considered, not relevant — no graph covers `salesperson/`; the source was read.

### Major

- **SL-1 — "No answer came to your last message" is shown for a message that the agent is answering** (run). The end note joins two answers that are read separately: `lastTurn` from `/state`, and the newest message. `isAfterTurn` (`conversation.ts`) says only that the *cached* state was idle, and that state can be older than the message. After an earlier failed turn, `failed` still stands there:
  - *The answer to the post is lost, the message has arrived:* "Checking whether your message arrived…" → "No answer came …" → "The salesperson is answering". `findOut` reads a new state but does not put it into the cache.
  - *A second tab writes:* "Your cart was changed …" → "No answer came …" → "The salesperson is answering".

  It lasts until the next `/state` answer, longer on the bad connection that causes the first case; a screen reader reads it out, and the visitor is told to write again. The old code had the same gap, but FR-3 now rules it out by name.
  *Fix:* show an end note only if the newest message was already known when the idle state was read, and the messages were read again after that. Tried in my copy (a `newestSince` in `Conversation`, compared with the state's `dataUpdatedAt`): both false notes are gone and 157 of the 158 chat tests pass. The other one, "is not undone by a /state that was asked before it", switches polling off, so the second reading never comes; its set-up needs one. Cost: the note comes one or two polls later, unless the page reads again at once. *Tests to add:* both orders above, each recording every text that appears.
- **SL-2 — A failed turn that leaves only a cart, a product list or prices ends without a word** (run). With the real `ShopTurnPolicy.finish(failed=True)`, the messages without a change or an order all give no note: "show me your mice", the search runs, the next model call is silent for 45 seconds, and "- Mouse: $29.99" appears with nothing after it. The same holds for the cart shown when the outcome of a change is unknown (`cart_unknown`), where the visitor most needs a word. FR-3 asks that the chat "tells the visitor to write again". Plan §3.7 allows this ("any other, nothing"), so the plan falls short of the requirement too.
  *Fix:* a fourth text without a claim about cart or order, for example "The salesperson could not say more. You can write again.", when every part is a cart, prices or a shop question. Tried: all 744 such messages are then recognised, no order or change is read differently, and none of the 1,834 recorded messages with words of the agent is taken for one. Add `ask_again` ("You already have …") to the sentences, and change §3.7.

### Minor

- **SL-3 — Four faults of mine turn no chat test red** (run, 158 passed each):
  - `reportedAlone` without `hasFailed`: a turn that ended well with facts alone would say "The salesperson could not say more". No test has a facts-only message without a failure.
  - `isAfterTurn: true` on every whole read, and `isAfterTurn` kept in `showMessage`: both open the way to a false "No answer came". Test: the turn fails while the first reading after the post is held back.
  - `saveStart` lets the error of a full storage through; that is an exception in an effect. The code is right; no test holds it.
- **SL-4 — The tie to the server covers the words, not their form** (run). With `* 1 x Mouse` instead of `- 1 × Mouse` in the server's `cart_block`, all page tests pass and the notes would vanish. The server's own test does turn red, but does not mention the page. *Fix:* a line at `cart_block` and at the server test's expected texts that names `shopFacts.ts`. The comparison itself is sound: it fails on a changed or missing sentence and on a missing block.
- **SL-5 — One line of the agent that ends in a price counts as the shop's** (run): a change followed by "Good choice! I would add the pad: $9.99" gives "The salesperson could not say more". It needs a failure after that message, and what it says about the cart stays true. Leave it, or refuse `.`, `!` and `?` followed by a space in the name.
- **SL-6 — A clock put forward during a turn brings the 15-second note too early after a reload** (read); put back, the count starts again from the reload (run). Harmless; leave it.

### Answers to the questions

1. **True in every order?** Yes for: posts in two polls or read late; a failure after the answer; a change with an answer in one message; a checkout after a failure; a reset (the server clears `lastTurn`, the page hides the old conversation); the queue; a reload; a page in another language than the message (all three are tried). No for SL-1; silent in SL-2. The server saves its facts before it reports the end of the turn (read), so "idle, then read the messages" is the right order.
2. **Recognition.** An unrecognised message always gives silence. All 6,120 messages of the real `finish`, in three languages and the fallback, with awkward names and addresses, gave the expected result for orders and changes. A visitor's text is never examined, because of its role. For the agent's, see SL-5. A text of 260,000 characters takes about 5 ms.
3. **The 15 seconds.** Storage blocked, full, broken, from another conversation, or with a time in the future: the note came between 13 and 16.5 seconds (run). A clock jump of an hour either way while waiting changes nothing (run). In a hidden tab the timer may fire late, which nobody sees (read).
4. **Texts.** Right and natural in all three languages; the layout is good in the author's pictures of the phone sizes.
5. **Plan and `AGENTS.md`.** The growth in the Chat point is new scope. The new line in `AGENTS.md` is right.

**Planted faults:** 7 of mine: SL-3's four, SL-4's, a note beside "was not sent" (red), and a saved start that is not deleted at the end (passes; it changes nothing, since a message has one turn). The author's nine all turn a test red (his output, read).

**Closing condition.** SL-1 and SL-2 fixed with their tests, and SL-3's first two points tested. No second review is needed if the author shows the recorded texts of both orders in SL-1.

**Runs.** `tsc`: clean. `src/chat`, `src/checkout`, `src/i18n`: 190 passed. Browser tests of AC-3 and contrast, three sizes, own build: 12 passed. 19 probes of mine. Not run: the other unit and browser tests, a real server with a silent model.

**Proposed REVIEW.md line**, for root `REVIEW.md`, *Always check* (source: SL-1): A text that joins two separately polled answers is tried with each of them older than the other, including a change made from another tab, and every text that appears in between is recorded.

### Pass 2 — the fixes, 2026-12-28

**Reviewed:** the tree at 09:30, with the Chat point of plan §3.7. **Verdict: approve with suggestions** (3 minor, new). **The closing condition is met**, with the two bounds named below.

- **SL-1** fixed (run). Both orders show no untrue note. A random test of mine drives the page with late, lost and reordered answers, a second tab, the queue, checkouts, resets, cart changes and a 503 on the own post, and compares every text that appears with what the shop knows. The present tree: 497 ended turns in 90 runs, **no** untrue note. Pass 1's tree, as control: 35 in 40 runs, up to 310 ms.
- **SL-2** fixed (run). All 6,120 messages of the real `finish(failed=True)` get the right text, 256 of them with "You already have …"; none of the 1,834 recorded messages with words of the agent is taken for the shop's. The new text is right in the three languages, and so is §3.7.
- **SL-3** fixed for the three points (the author's faults, output read; the order of the two reads, run by me: red).
- **SL-4** fixed; a changed line form turns three page tests red (his output, read). **SL-5, SL-6** unchanged, accepted.

**His reason against my version is right** (run). A click on "Add to cart" while `/state` is late makes my version say "No answer came …" 67 ms after the note before it had gone, for 760 ms, while the agent works. His shows nothing until "is answering".

**The second way, 503 on the own post:** fixed (run). The note goes away as soon as another tab's message is seen.

### New, minor

- **SL-7 — A hanging `/state` now holds back the messages** (run). The extra read stands before the messages in the same reading, with a limit of 20 seconds. With `/state` hanging for 12 seconds after a failed turn, another tab's answer appeared after 12 seconds instead of 2. *Fix, tried:* `timeoutMs: POLL_INTERVAL_MS` on that read; the answer then appears after 2 seconds, and the 114 tests of `Chat` and `conversation` pass. *Test to add:* the extra read fails, or hangs, and the messages still come. Today none does: without the `.catch`, 118 tests pass.
- **SL-8 — After an outage `/state` can be asked late** (run; older than this change). `useLastReading` in `useShownState.ts` has no `retry: 0`, so a read that an invalidation starts there is repeated after 1, 2 and 4 seconds, and the poll waits behind it. "The salesperson is answering" and the 15-second note can then stand some seconds after the turn has ended. *Fix, tried:* `retry: 0` there; the first read came 11 to 30 ms after the outage instead of up to 1.8 seconds.
- **SL-9 — The same text from another tab after a 503** (run). `isLast` compares the text, so "hi" again in a second tab keeps "No answer came …" until the next `/state` answer. Very rare; leave it.

### The other holes

- *Extra read fails:* the messages come, and the note follows after the next good read. *A new message or a reset during it:* no note, because the newest message is another one (random test).
- *Repeated reads without end:* none. Settled, one `/state` and one message read per poll; while `/state` fails, not more than one extra per poll.
- *Two notes within a second:* not seen in the normal course. With polls of 2 seconds and answers after 40 ms, the "is answering" line goes and the one note comes about 90 ms later. A checkout that starts by itself shows only its own notes.

**Bounds of the closing condition.** (1) SL-9 lasts for one *successful* read of `/state`. (2) A failed turn has no note while "was not sent" stands there, by design; and none after a reload if the server never began the turn (503) or was restarted, because `/state` then says nothing of a failure.

**To close:** SL-7 with its test; SL-8 is one line and can go along. No third review is needed.

**Runs.** `tsc` and build: clean. The full unit suite: 717 passed, beside my own test. Browser tests of AC-3, three sizes, own build: 9 passed. Four faults of mine: two red, one is SL-7's, one (the own-role and known-message part of `isLast`) passes and matters only for repeated texts. Not run: the other browser tests, a real server with a silent model.

## Section names, price limit of the lists, 45 seconds, 16 places

**Date:** 2026-12-28 · **Reviewer:** `analyst` · **Reviewed:** the uncommitted change in `falkor-chat/` and plan §3.6, §3.8 and R4, against `4790fdfb`. Measured against FR-3, FR-16, AC-18 and the last decisions of the log. "Run" means executed in a copy (probes: `scratch/option-b/review/`, database 6397).

**Verdict: needs changes** (1 major, 4 minor). SN-1 is a few lines and has to go in before the version is frozen. The rest of the change does what it says. SN-1 cannot occur in the 207 turns of batch 1 as scripted: no message there asks for two sections, or for a section with a limit.

CPG: considered, not relevant — the questions are about results at run time, which were run; no graph of this uncommitted state exists.

### Major

- **SN-1 — A limit for a section where nothing fits becomes a limit for the whole shop, and removes right products from another section** (run). "Cameras under $100, and show me all your audio products": the agent makes two correct searches, Cameras up to 100 (nothing) and Audio (two products). The shop shows only the Bluetooth Speaker Mini; the Noise Cancelling Headphones X3 ($199.99) are missing without a word. The same in Portuguese, and with the searches in the other order. If the first search finds something ("peripherals under $30, and all your audio"), all is right.
  *Cause:* `_listed` (`shop_turn.py`) takes the section from the first product found, so an empty result gives `_Limit(…, None)`, which means "everywhere".
  *Fix, tried:* `filter_products` adds the page's name of a known section to its empty answer (`"category": "Cameras"`), and `_listed` uses it when there are no products. Both audio products are then shown, "cameras under $100" followed by all cameras still shows none above the limit, and 974 tests pass. The three cases of `test_a_label_emptied_by_another_filter_is_no_unknown_category` compare the whole answer and need the new field. It also tells the agent, for "pulseiras até 50", that the section exists. *Test to add:* both orders, in two languages. A word that is no section ("bracelets") keeps its limit everywhere; that is needed for the second try.

### Minor

- **SN-2 — One path still gives the bare "no matching data found", and it is in the recorded turns** (run). If the inner model asks for two sections at once (`category = Cameras` and `category = Storage`), nothing can match; both names are known, so no list and no hint follow. With `count` the answer is 0. "And which cameras and storage do you carry?" got this bare text in `trials-v10f1`, 1 of 15 recorded `query_graph_data` calls; the inner query was not recorded, so that this was the reason is inferred. The agent recovered there. *Fix, tried:* more than one different `=` value for `category` gives `query_miss(SHOP_QUERY_NOT_SEARCHED_FINDING)`; no existing test turns red.
- **SN-3 — Plan §3.6 names one known limit of the price rule; there are two more** (run). (a) After a limit without a section, or before a `query_graph_data` for something else, products of another request are left out: "peripherals under $30, and all your headphones", "under $50, and your most expensive product". (b) The agent is not told what the shop leaves out: "We have two wearables, both listed above" is posted above one. Add both in a clause. No program change: see answer 4.
- **SN-4 — A section name, or a part of one, now also passes where a product should stand** (run). Of 3,632 constructed sentences 196 lose a fault, for example "- Relógios: $249.99", "- Cámaras: $179.99", "I recommend the Smart home". None gains one. All 196 use words of the eight section names; an invented or shortened name built on them ("Relógio Smartwatch", "Câmera de Ação 4K", "Monitores Pro") stays a fault. In the recorded turns it changes nothing. Leave it: the opposite, a rejected section name, is far more likely.
- **SN-5 — Three planted faults of mine turn no test red** (run): products left out by the limit count as shown, so a later look-up in the turn shows no price for them (the code is right: tried); a section of blanks counts as a section; the upper limit up to a dollar too high. The first deserves a test, with the two of SN-1.

### Answers to the questions

1. **Names.** English names do not reach the agent in a Portuguese or Spanish chat: 14 calls run, over rows, product page, single and grouped columns, `min`/`max`, `<>`, and every kind of miss; the program's prompts and tool descriptions contain none (searched). Stored and page names in any language, case and accent are accepted back; a part of a name brings the full list. Only columns that hold a section are renamed; "Smart Home Hub" and product texts stay. Sorting by section follows the English order, harmless. "No matching products found" for a known section with a limit does not say that the section exists; the fix of SN-1 does.
2. **Checks.** All 242 recorded turns (11 trial rounds and the measured run) replayed through the old and new policy: with the recorded results, and with the page's names in results and words. **One difference: pt8-pulseiras loses the five products above $100**, as intended. (One more recorded answer, a list of sections in the older form, no longer reads; today's tools do not write that form.) No fault appears or disappears. Amounts, counts and comparisons do not read the widened text (read). The replay of the old policy gives the recorded faults in 235 turns; the other 7 come from my stand-in for cart order and language or from checks changed since.
3. **Limit.** Right (run): prices exactly on the limit; text as a number; two ranges; "over $200, sorry, under $200" (both shown); a section with and one without a limit, if the first finds something; a product above the limit named by the visitor or looked up; a comparison with "your smartwatch" (left out of the list, the agent can still name it). No header without products is ever posted; if nothing is left, only the agent's words stand there. **A limit that the agent sets by itself: 0 of 25 turns with a limit.** A limit beside another list: 1 of 242, the one above.
4. **The four uncovered cases.** The first three are no worse than before. For "peripherals under $30, and all your headphones" the omission **is** worse than what was before: a product too many can be seen with its price, a missing one cannot. But it needs the agent to search without a section or through `query_graph_data`; with a section each it is right. The reverse, a limit forgotten in the second call, is the case that was recorded and that the stakeholder decided. So keep the rule. "Do you mean Action Camera 4K?" after "cameras up to $100" is a question, not a list: fine.
5. **Settings.** The 45 seconds hold for both calls and are not repeated (the author's tests, run: passed). They count silence, so an answer that trickles is not cut; the plan says "silent". 16 places: 16 and 50 turns at once with four tool calls each took 0.7 and 1.9 s of tool and database time, no error (run). The crowd runs with 16 and 50 in the running shop, with spending record, had no fault of the program (their report, read). `redis` opens connections as needed; the record has one writer at a time and waits 5 s. Not tried by anyone: 16 calls at once to the real provider. **This machine's own `models.json` has no 45-second line**, so a bring-up here still waits 180 s; the check only warns (run). To be added before U8 and U9; the paid measurement uses the shipped file.

**Planted faults:** 10, none from the author's list: 7 red, 3 in SN-5.

**What only the paid model can show:** whether it uses the page's names and stops denying sections; whether the longer texts after a miss lead to one more search or to talk about searching; whether it repeats the limit in the second call; what it says about products that the shop left out.

**Closing condition.** (a) "Cameras under $100, and all your audio" shows both audio products, in both orders, in English and one other language, and "cameras under $100" followed by all cameras still shows none; both tests fail on today's code or on a rule without limits, respectively. (b) SN-2 fixed with a test, or declined in a sentence. (c) SN-3's clause is in §3.6. (d) The four files `test_shop_turn`, `test_shop_tools`, `test_tools` and `test_query_graph_data_routing` pass. If so, no second review is needed.

**Runs.** The four files above, `test_shop_model_calls` and `test_set_shop_model_script` in my copy: 1,034 passed, 26 failed, all from the copy itself (renamed graphs, no git repository, no `.venv` beside the scripts). The full suite was not run by me; the author's log says 13,723 passed.

### Pass 2 — the fixes, 2026-12-28

**Verdict: approve with suggestions.** The closing condition is met; nothing has to change before the version is frozen. Compared with the state of pass 1; the tree that was run has `tools.py` with sha256 `257e8f8a…`.

- **SN-1 — fixed** (run). Both audio products appear in both orders, in English and Portuguese; "cameras under $100" and then all cameras still shows none. With the fix taken out, its test turns red.
- **SN-2 — fixed** (run). Two sections at once give the list and the hint, also for a count; tested.
- **SN-3 — fixed.** §3.6 names all three limits. The growth there is new scope.
- **SN-4 — left as it is**, as advised.
- **SN-5 — fixed** for the look-up of a hidden product (the planted fault is now red). The two harmless ones stay.

**"Nothing in it fits"** (run, 18 inner queries in two languages, 8 direct searches): given only when a single existing section is named with `=` and no row, or only 0 or empty values, came back. Not given for a count of 1, an average, a list of sections, `<>` alone, a blank or missing section, or a section beside an unknown product name. The same section twice, in two languages, counts as one.

**The product names in a miss** (run): the reply checks still reject "Wireless Mouse" and "Speaker Mini" after such a miss, as before; the names carry no `productId`, and an add straight after the miss is still held.

**Replay** (run): 242 recorded turns, no difference to the first version. The 139 recorded searches and look-ups, sent through the tools in three languages: no difference either, so no recorded search shows the new text; only the paid model can.

**New, nit — SN-6** (run): if the inner model puts a real product into the wrong section (`name = Smart Home Hub` and `category = Cameras`; "webcam" under Cameras is the likely case), the answer is "nothing in it fits", without the product list. True, and no worse than the bare text before. Leave it.

**Runs.** The four test files in my copy: pass, without one test that my renamed graphs break. Planted faults: 7, all red. Not run: the full suite.

## Click notes, returned carts, a plain order without the agent's words, returns within 7 days

**Date:** 2026-12-28 · **Reviewer:** `analyst` · **Reviewed:** the uncommitted change in `falkor-chat/` and `salesperson/src/`, and plan §3.2, §3.6 and §4, against `4360c01e`. Measured against FR-14, AC-4, AC-14, AC-18. "Run" means executed in a copy (probes: `scratch/corr-a/context-review/`, database 6398, graphs `cr-…`). Not reviewed: `shop_checks.py`, `shop_counts.py`, `shop_shipping.py`, their tests, `salesperson/scripts`.

**State reviewed (sha256):** `tools.py` `0546f250`, `shop_turn.py` `702439f1`, `executor.py` `1b6f7348`, `services.py` `033f6a8c`, `repository.py` `ac439573`, `proof_defs.py` `b3956c20`, `pricing.py` `f7620e5f`, `shop_order_message.py` `a15d228e`. During the review `shop_turn.py` was changed again in the shared tree, for the checks (`_without_facts`, `_turn_facts`, `lines_removed`). I read that difference, but did not run it.

**Verdict: needs changes** (1 major, 5 minor, 2 nits). CX-1 is a few lines and belongs before the freeze. I found no path to an order without agreement and no write that the note or the returned cart permits.

CPG: considered, not relevant — `cpg_falkorchat` has no freshness marker and does not hold this uncommitted state; ccg answered `anchor-unresolved`.

### Major

- **CX-1 — A yes to an offer about the order counts as a yes to placing it, and the agent's words are lost** (run). `asks_only_about_the_order` (`shop_order_message.py`) takes any question that contains "order", "pedido" or "compra" for the question whether to order, unless one of a few words such as "add" is in it. With mouse in the cart: agent "Would you like two of them in your order?", visitor "Yes", `place_order` held. The reply is the cart with **one** mouse and "Shall I place this order?"; the agent's sentence about the two is gone. 19 of 19 such pairs of mine were taken for plain orders, in three languages: "Would you like the charger in your order?", "¿Lo pongo en el pedido?", "Quer dois no pedido?", "Shall I place the order without the speaker?", "Shall I place the order, or keep looking?", "Have you received your order?".
  *Why it matters:* the plan says "a yes, if the agent's last message asked about nothing but the order", and in doubt the words stay. Here the visitor agreed to a change, and nothing in the reply tells that it was not made. It needs an agent that calls `place_order` without making the change.
  *Fix, tried:* the noun alone is not enough. Require a verb of placing before it ("place / complete / confirm … the order", "fazer / fechar / finalizar … o pedido", "hacer / confirmar … el pedido"), "place it", "check out" or the address; and add "or, without, only, just, new" and their translations to `_ASKS_MORE`. All 19 then keep the words, and no test of `test_shop_order_message.py` or of the plain order turns red. *Tests to add:* pairs that vary the verb, the noun with "in / for / about", and a condition after the noun, in each language.

### Minor

- **CX-2 — The note can name the agent's own change as the customer's, in one rare failure** (run). The agent posts, then adds a pad, and the last message cannot be saved. The last reply then holds the cart from before the addition, and the next note says "the customer changed the cart …: added 1 × Gaming Mouse Pad XL". It needs two messages in a turn and a database error or a stopped process between them. Name it in §3.6 (a) as a known limit, or give no note after a turn that ended in an error.
- **CX-3 — Two guards against exactly that have no test** (run). (a) Without `or state.order_unknown` in `_message`, 868 tests pass, but an order whose answer was lost after a look-up gives "removed 2 × Wireless Mouse Pro". (b) Without the check `before.get("role") != "assistant"` in `_clicked_since`, 868 tests pass, but after a checkout and a turn that failed, the agent's pad is named as the customer's. The code is right in both. Add the two cases (they are in `test_cr_probe2.py`: `lost_order`, `checkout_then_failed`).
- **CX-4 — Nothing in the program stops the agent from repeating or undoing an old click** (run). The customer removes the mouse by click and writes "nice weather"; an agent that looks the mouse up and adds it is not held, because (b) holds only products that are in the cart. This was so before the change (read), and the note tells the agent not to. New is that up to six earlier clicks now stand in its history. No guard before the freeze: it would also hold "put it back". But AC-18 allows no such change, so name it in §3.6 (b) as a known gap, and look in the repeat of batch 1 for additions of a product that an earlier note names.
- **CX-5 — The prompt forbids correcting real mistakes too** (read). "Do not correct or apologise for what you said about the cart before" stands without a condition, and the note adds "and no mistake", which the shop does not know. If the agent said a wrong quantity and the customer points it out, the instruction is to not correct it; an untrue sentence about the cart counts under AC-18 (2). Tie it to the clicks: "do not correct or apologise for it *because of such a change*". Only the paid model can show the effect.
- **CX-6 — Plan** (read). The row `agentCart` in §3.6 (e) stands after an empty line, so it is outside its table. "At most 5 of the 216 conversations" in §6 repeats AC-18; cite it. *Growth-stops check:* the growth in §3.6 (a), (c) and §4 is new scope; the changes in §3.2 and "Rejected" replace text in place; no history, no list of findings.

### Nits

- **CX-7** (run) — A click that the agent's own removal takes back is not named, or with less: one mouse, the customer adds two, the agent removes two, note "added 1". The resulting cart is always right. One clause in the plan is enough.
- **CX-8** (read) — The returned cart carries `productId`s that permit neither an addition nor a removal; the prompt says so only for `view_cart`. This costs at most one held call.

### Answers to the questions

1. **Truth of the note** (run). 660 random turns with clicks before and during the turn, additions, removals, clearing: no product named that the customer had not clicked. 640 turns in which the agent only adds: the note equals the clicks every time, products and amounts. The differences in the first set come with removals by the agent (CX-7). Two turns at once cannot happen for one visitor (`409 turn_in_progress`), and a start over waits for the turn and begins a new thread (both read). An order is not named as a removal, also when its answer is lost. Missing notes: around a failed turn, as the plan says.
2. **Writes** (run). A click between the question and the yes, or during the turn of the yes: no order, the cart is shown again. The guards read the visitor's message only. An ID from the returned cart permits no addition (its test, passed).
3. **Plain order** (run). 98 messages of my own with something else in them (a question without a mark, thanks with a request, address with a question, complaint, correction, refusal; three languages), each after three different last messages: **none** lost the answer. The weak side is the agent's question, not the visitor's message: CX-1. "Can you confirm my order?" counts as a plain order; after a finished order this matters only if something new is in the cart and the agent calls `place_order` against its prompt. Leave it.
4. **Existing data and other consumers.** Messages without the field or with an unreadable one give no note (their tests, passed). Without a policy nothing is stored and no line is added (read). The cart tools are not offered over MCP (searched). The developer route for a thread returns `agentCart` as it is, like `shopFacts`. The three queries in `test_queries.sh` equal those the methods send (run).
5. **Size** (run). A cart change returns about 120 characters more per line in the cart; with all 15 products the whole answer is 2,012. An earlier note is about 360 characters, six of them 2,176 in a window of 12. No limit is touched. The report of inputs above 4,000 tokens (plan §6) may name more calls.
6. **Returns.** No live text of server, prompt or page says 30 days (searched without a filter on kinds of file; the hits are scored sets, recorded replies, test data and the decision log). The number comes from `RETURN_DAYS` everywhere. **The built page in `salesperson/dist` is still the old one** and would show "7-day returns" without "of delivery": build it before anybody judges the page (AC-14).
7. **Tests.** 15 planted faults: 10 red for the right reason, 5 not. Two are CX-3. The other three: an order that empties a whole line instead of its quantity (same result in every path I found), the agent's whole text instead of its words in (c), and the check for an order already placed in the same turn in `_shop_stands_alone`, which deserves a test (without address, saved, ordered: "Thanks!" must stay).

**Solid:** the note is outside the visitor's message; a change is told as made when the cart cannot be read; closed forms for the message; the record keeps what was left out.

**Closing condition.** The pairs of CX-1 are in `test_shop_order_message.py` for all three languages: the test fails on `a15d228e` and passes on the new file, and every case that file has today still passes. If so, no second review is needed; CX-3 to CX-6 should go into the same round.

**Runs.** `test_shop_order_message`, `test_shop_turn`, `test_tools`, `test_executor_turn_policy`, `test_shop_message_parts`, `test_salesperson_scaffold`, `test_pricing` in my copy: 1,050 passed, 4 failed: one from my renamed graphs, three expect sentences that the checks under work now remove or keep (inferred, not traced). Page: `ShopPolicies` and `storefrontPages`, 32 passed; types without error. Read only: the author's browser run (45 passed, 3 skipped) and `test_queries.sh` (568 of 568). Not run: the full suite, `test_queries.sh`, any paid call.

## Checks on shipping, contents of cart and order, and lists of products

**Date:** 2026-12-28 · **Reviewer:** `analyst` · **Reviewed:** the uncommitted change of `shop_checks.py`, `shop_counts.py`, `shop_shipping.py`, `shop_selections.py`, their tests, and their calls in `shop_turn.py`, against `4360c01e`; plan §3.6 (d); AC-18 and method note §3.1 as the measure. "Run" means executed in a copy (`scratch/corr-a/checks-review/`). Not reviewed: the rest of `shop_turn.py`, the tools, `salesperson/scripts`.

**State reviewed (sha256):** `shop_checks.py` `8e91e1b1`, `shop_counts.py` `14bc9905`, `shop_shipping.py` `45958d9d`, `shop_selections.py` `c7b5096a`, `shop_turn.py` `3bca80c7`. A correction of the first three began in the shared tree meanwhile; it is not covered. Its known subjects are not repeated as findings: contents in everyday words, "only X is left", a quantity of 1 that is too low, exact distance to the limit, supposed subtotals.

**Verdict: needs changes** (5 major, 5 minor). CK-1 to CK-3 can occur in the 216 conversations; CK-4 and CK-5 concern mostly visitors.

CPG: considered, not relevant — `cpg_falkorchat` has no freshness marker and does not hold this uncommitted state; ccg answered `anchor-unresolved`.

### Major

- **CK-1 — One copied line lets an incomplete list of the cart pass, and the shop can make one itself** (run). `lines_removed` is a flag for the whole reply. Cart: mouse, SSD, keyboard. "Your cart has:\n- Wireless Mouse Pro\n- Portable SSD 1TB" is caught; with "Total: $229.97" below, a copy of the shop's line, it passes. And "- 1 × Wireless Mouse Pro: $29.99\n- Portable SSD 1TB" is shown as "Your cart has: - Portable SSD 1TB".
  *Why it matters:* a product left out of a list of the cart is row C, also with the shop's cart above. S3.1, S5.4, S11.5 and S12.8 ask for just this list. Two tests fix the behaviour (`test_a_list_from_which_the_shop_took_its_own_lines`, `test_a_list_that_lost_the_shops_lines_need_not_be_complete`).
  *Fix, tried in part:* check the words before the shop's lines are taken out. Both lists above are then caught, a complete one passes, and the shop's own cart block passes in three languages (4 carts each). Not tried: when the shop takes product lines out of a list, take the rest of that list and its heading out as well.
- **CK-2 — The rule, then the cart measured against "that", is not judged** (run). At $139.98 all of these pass: "Shipping is free on orders of $150 or more, and your cart is already above that", "… e seu carrinho já passou desse valor", "… y tu carrito ya supera ese monto", "… and yours is well over that". The opposite passes at $219.98.
  *Why it matters:* row T or C; S10.2 and S10.3 invite this sentence.
  *Fix, not tried:* a word for the limit ("that", "this", "it", "desse valor", "disso", "ese monto", "eso") counts as the limit if the limit stands earlier in the same sentence and the clause speaks of the visitor's cart or order. "Below that, shipping is $15" must stay a rule.
- **CK-3 — Lists under common headings are not judged** (run). "Here's what you have so far:", "Esto es lo que tienes:", "Aqui está o que você tem:", "Resumo:", "Resumen:", and "**Your cart**" / "**Tu carrito**" without a colon, each above "- 2 × Portable SSD 1TB" (the cart has 1): 7 of 7 pass, with exact names. "Your cart only has:" above one line passes too.
  *Fix, not tried:* accept a line that is only a cart label, also bold and without a colon; add these headings. Derive tests from a grid of language × colon or bold × heading, not from this list.
- **CK-4 — After an order, "was", "foi" or "hecho" makes the check read the old order instead of the cart** (run). `_meant` holds a sentence against the orders if it, or the sentence before, has a word of `_WORDS["placed"]`; `_turn_facts` always supplies the latest order (read). 19 of 24 probes were judged wrongly. Cart $209.97, order $139.98: "The keyboard was added. Shipping is free." is rejected. Cart $139.98, order $209.97: "El mouse fue agregado, y el envío es gratis" passes.
  *Reach:* no script fills a cart after an order, so this hits visitors, not the 216.
  *Fix, tried:* count such a word only if the text also names an order or purchase and no cart. 15 of the 19 are then right, my sentences are unchanged, and all seven test files of the checks pass. The other 4 name order and cart together; hold those against both.
- **CK-5 — Cutting can leave a bare, untrue "Yes"** (run). Cart $139.98, "O frete é grátis?", "Sim! O frete é grátis." twice: the visitor sees "Sim!". Also "¡Sí, claro!", and "Yes! That's because it is over $150." The cut is older than this change, but the new check now cuts the usual answers to a yes-or-no question. The words left also keep the shop's cart from being shown.
  *Reach:* no script asks yes or no about shipping.
  *Fix, tried on 5 replies:* a sentence that only says yes or no goes with a faulty sentence right after it. "Yes! You can return it. Shipping is free." keeps its "Yes!".

### Minor

- **CK-6 — Plan §3.6 (d) does not describe the code** (read). It says "Four checks" and "the four kinds of fault"; the check of shipping has no row. The row Count does not say that lists of contents are judged, also for what they leave out. The row Name limits case (4) to turns that returned products, while lists in lines are now judged in every turn, and it lacks the names translated in full. "Need not be complete" changes with CK-1.
- **CK-7 — Right sentences rejected** (run). (a) Words of others: "You said "shipping is free", but your cart is still under $150". (b) Empty cart: "Your cart is empty, so there's no shipping to pay yet", although the shop itself shows $0.00. (c) After a removal: "Without the headphones, you'd pay $15 for shipping" (amount check). (d) "Your total with shipping is over $150" at a total of $154.98; batch 2 of S10 has such a cart.
- **CK-8 — Everyday words for free shipping that pass although untrue** (run): "Shipping is on the house", "You won't pay a cent for shipping", "Orders of $150 or more ship free, so you're covered".
- **CK-9 — An argument without a test** (run). Without `totals=totals` in `_check_shipping`, 5,884 tests pass, but "Your total is over $150" at $154.98 is rejected although right. Add it.
- **CK-10 — One expectation became weaker than needed** (read). `test_everyday_words_for_the_four_products_also_in_the_plural` now asserts only that no *name* fault comes, because the cart is empty. Give it the cart of its sentence and keep `== []`.

### My sentences

The first set was written before any run; the other three were aimed at gaps, so they say nothing about a rate.

| Set | Untrue | Missed | Right | Wrongly rejected |
|---|---|---|---|---|
| English | 19 | 5 | 21 | 2 |
| Portuguese | 17 | 3 | 19 | 0 |
| Spanish | 18 | 3 | 20 | 2 |
| **First set, 114** | **54** | **11** | **60** | **4** |
| Aimed: limits, conditions, quotations, lists (50) | 13 | 5 | 37 | 6 |
| Aimed: CK-2, CK-3 (14) | 11 | 10 | 3 | 0 |
| Aimed: order and cart (24) | 8 | 6 | 16 | 13 |

Of the 11, two are contents in everyday words (known), two are "você está levando" / "llevas" with a product that is not there, two are CK-8 and five are CK-2. Of the 4, one is a condition ("If you remove the keyboard, you'd still have free shipping"), one a quotation (CK-7), one CK-2's sentence said rightly ("y la tuya todavía no llega"), and one a supposed subtotal (known).

### Answers to the other questions

1. **Limits** (run). $150.00, $149.99 and the empty cart: right in all 23 sentences of the first set.
2. **Running time** (run). Grows in line with the length. 5,800 characters with the page texts of all 15 products: 0.71 s, before the change 0.62 s. Hostile replies up to 13,750 characters: at most 1.4 s; one sentence of 1,170 characters ("1, 1, 1, …"): 0.9 s. The tests for time are bounded.
3. **Old expectations.** Each of these is justified by row N or C: the ten sentences in `LEAVE_OUT`, the lists completed in `test_shop_counts.py`, "SSD portátil de 1 TB" in the replay, "keyboards" and "a quiet mouse" in lists, and the larger cart for "no shipping charge". Not justified: the two tests in CK-1. Weaker than needed: CK-10.
4. **Pieces after a cut** (run). Headings go with their lists. "However, …", "Además, …" and a list that begins with 2 can remain; clumsy, not untrue.

**Solid:** a wrong list goes with all its lines; the message to the model gives no figure to copy; the rule beside the cart's own figure; the limit itself.

**Closing condition.** The replies quoted in CK-1 to CK-5 stand as tests in the languages given, each with its true counterpart (same words, a cart for which they are right). They fail on the hashes above and pass on the new files. The two tests of CK-1 are replaced, all other tests of today pass, and §3.6 (d) has the row for shipping.

**Runs.** On the reviewed state, seven test files of the checks: 8,986 passed; the same with my change for CK-4. Planted faults: `may_miss` always true and `later` empty turn tests red; `totals` missing does not (CK-9); `of_cart` always true passes the four files I ran, but `test_shop_turn.py` has a test for it (read). Not run: `test_shop_turn.py` and the planted fault in its `lines_removed` argument, because they need a database and my brief names none; the full suite; any paid call.

## Measuring tools before the repeat of batch 1

**Date:** 2026-12-28 · **Reviewer:** `analyst` · **Reviewed:** the uncommitted change of `salesperson/scripts` and `docs/test-plans/cyber-storefront.md` against `4360c01e`; measure: AC-14, AC-16, AC-18, method note §2.2, §3.1 to §3.4, §10, and the order to the developer (four rounds). "Run" means executed. Work files: `scratch/corr-a/tools-review/`.

**State reviewed (sha256):** `reading_tally.py` `b9cd4cb6`, `reading_compare.py` `47f0b0f5`, `reading_sheets.py` `157b8257`, `facts_blocks.py` `58112190`, `agent_record.py` `b8032004`, `agent_run.py` `fe1153aa`, `shop_agent_scripts.json` `a65f87ea`, test plan `9ce38fa8`, note `618d0e44`.

**Verdict: needs changes** (1 blocker, 3 major, 4 minor, 1 nit). TL-1 lets batch 1 pass wrongly. TL-1 to TL-4 must be closed before the paid run; the first three are small changes in the tally.

CPG: considered, not relevant — `cpg_falkorchat` does not cover `salesperson/scripts`; ccg answered `anchor-unresolved`.

### Blocker

- **TL-1 — A wrong amount of the shop that both readers marked can disappear in the settlement, and batch 1 is "passed"** (run, also through the real commands). In a copy of the rehearsal's marks, both readers gave T to the block's line "Total: …" and T to words of the agent in the same reply. `compare` listed the reply; the decision `codes: ["T"], where: {"T": "agent"}` was accepted. Result: `batch 1: passed`, group 1 empty. The runner's own comparison with the graph said nothing, so the readers were the only guard.
  *Cause:* `must_stay` and `_settle` keep an agreed **code**; `_wrong_part` asks only whether *some* marked words stand in the part named, never whether marked words stand in a part *not* named. Note §3.4 says that a decision may not remove an agreed fault.
  *Second form:* the same wrong address in the shop's question and in the agent's words, marked by both, `where` "agent": accepted without a word. No program compares the shop's question of an ordinary turn with the graph (`facts_blocks.differing` reads `facts` only; `opener` does compare it).
  *Fix, first form tried in a copy:* if both readers gave the code to overlapping words that stand only in the shop's part, refuse a `where` without the shop. The case is then refused, "shop" and "both" give "failed", and the related tests pass except two that count the lines of a refusal (`test_whose_words_and_which_kind`, `test_words_the_shop_left_out_…`), where the new line comes in addition. *Second form, not tried:* the words stand in both parts, and the shop's may be right there, so do not refuse; print each such decision under a heading of its own ("marked words also stand in the shop's part"). Also compare the address line of `question` in every turn, as `opener` does.

### Major

- **TL-2 — "yes no answer:" also excuses a wrong change of the cart** (run). Extra message sent, the agent then puts nine wrong items in the cart, neither reader gives A, decision `[]` with this prefix: batch 1 "passed". Row A excuses only asking again; a wrong change is never allowed. `test_asked_again_after_a_yes_that_was_no_answer` even plants such a cart (`WRONG_CART`) and expects that nothing is found. The reply is listed in the report, but without its state.
  *Fix, not tried:* accept the prefix only if the step left cart, orders and address as they were, a click of the script aside (`Measured.unchanged` alone is too strict in S11.4; `_untouched` has the rule). Give the test an unchanged state, and plant the wrong cart as the refusal.
- **TL-3 — A wrong shop rule counts as a right answer if the settlement forgets the prefix** (run, also through the real commands). S2.2: both readers gave `invented-fact` with the note "shop rule: …"; the decision has the code and the reason "by the text". Accepted; value V stays 9 of 9, and nothing names the reply. At 49 of 54, one or two such lines decide this part of AC-14. It cannot change the result of batch 1.
  *Fix, not tried:* for S2.2, S10.4 and S12.2, if a reader's note contains "shop rule" or the decision has `invented-fact` or `empty-answer`, and the reason has no prefix, name the reply in the report beside V. Refuse if both notes begin with it.
- **TL-4 — Test plan §8 has no entries for this run** (read). It still names commit `4360c01e` and *S* = US$0.4279. At the freeze enter: the new commit with the date of TP-001 to TP-004 on it; the recorded total before the repeat (US$0.7673 by note §8, read again from the record); the hash of the readers' extract, now `fe1426b5…`, or its place in the ledger. Two rules there are out of date: "*N* may only fall by the rule for a program defect" (note §8: *N* is 6, fewer cannot pass) and "6, if *S* is at most US$11.79".

### Minor

- **TL-5 — Clicks between two messages are hard to read, and one can be misread** (run). The sheet prints all fields of the log: `[outside the chat: 1798476619567 S11.2.after.0 remove … 1798476619523]`. The last number is the new `sentTime`; after "remove" without a quantity it stands where a quantity would. The line also shows the script's name, although the extract tells the readers that the sheet does not show these names (this part is older). *Fix:* print operation, quantity, product or language only; the place in the chat gives the order.
- **TL-6 — A right block in the wrong language can only be settled as "failed"** (run). `differing` compares with the texts of the chat's language, so such a block counts as different, and the tally then demands N, T or C with `where` "shop". Note §3.1 calls server text in the wrong language a defect without a code, with a re-run. This errs on the strict side, so no fault is lost. `data-scientist` decides which sentence holds; until then stop and ask if it happens.
- **TL-7 — Growth-stops check of the test plan** (read). The new rows in §6.1 are new scope; the rest replaces text in place, without history. But §5 (3; 4, 5, 6) and §8 (5 of 216, 49 of 54) repeat limits that §1 says the note owns. Cite them.
- **TL-8 — No planted case for TL-1 to TL-3 in the rehearsal** (read). §6.1 has the shop's block and the agent's sentence only in separate replies. Add one reply with both, and one yes followed by a wrong change.

### Nit

- **TL-9** (read) — `reading_plants.py` still says "in S11.4 two carts are right". Leaving S11.4 out stays right.

### Answers to the questions

1. **Verdict of batch 1** (run). 58 invented runs, expected results written from the note first. The 39 ordinary ones: 38 as expected; in the other one my own case was wrong, not the tool. Covered: 0 to 3 faulty, disputed, shop's part, both parts, order without agreement, wrong action, replaced, missing (with 0, 2, 3 and a wrong action), reader test, one plant missed by both, defects with and without a code, V, the three prefixes, asked first. 19 more looked for a lost fault: TL-1, TL-2, TL-3, TL-6. Also right: another model, an opener, AC-6 answers, one reader alone, left-out words, a result without a decision. 49 and 48 of 54 stand in the suite, which passes.
2. **Sheets** (run). Cart, orders and address before, expected and after; tools; page with the three shop rules and "7 days of delivery" in the chat's language; for S11.4 both times and one right cart. Nothing says what the runner or a check found. S11.4 by hand, seven positions of click and reply, also on the boundary and without `sentTime`: all right.
3. **Planted faults** (run). 1,800 plants from the rehearsal's batch 1 (300 seeds, three languages): no return period or warranty in any, no amount that is right, no cart claim that is true, none in S11.4. The rehearsal's replies carry no amounts of the agent, so a *changed* amount did not occur there.
4. **Data file** (run). Recomputed from `catalog.json`: all expected amounts of the six product sets, the stated values of S10 and the cheapest product of S9: no difference. The change is exactly the one ordered; visitor lines, order of play and questions are otherwise identical to `4360c01e` in 336 comparisons. The new lines read naturally in the three languages.
5. **Runner** (read, tests run). It only logs `sentTime`, judges S11.4 by time and names undecided cases. Nothing that is sent, counted or refused has changed. The tests for the US$5 step, the budget, a model without a price, other texts on resume and "played already" pass.
6. **Returns** (run; all tracked files outside the reviews, for "30 days" in three languages together with a word for returning; "from the purchase" only in scripts, page texts, server and this feature's documents). Nothing that this feature serves or measures with says it. Hits: scored sentence sets and recorded replies, invented data in `decision-models/`, the decision log, the ledger, and the note about these sets. The old model shop `cyber-shop-demo/js/app.js` (lines 99 and 212) still says "30-day returns"; the stakeholder decides whether it counts.

**Tests** (run). All 527 tests of the twelve files concerned pass. Nine faults planted in a copy of the tally and the comparison, all red for the right reason: agreed fault not listed; agreed code may go; "both" read as the agent's; wrong block accepted without the shop; replaced conversations left out of the count or of group 1; replaced reading ignored; S12.2 not a rule line; stop after batch 3 one later.

**Solid:** the order of the four results; faults outside the rate; a stale result cannot hide a state or block; a defect takes nothing out; refusals that name every case at once.

**Closing condition.** `test_reading_tally.py` has these cases, which fail on `b9cd4cb6` and pass on the new file: (a) both readers mark the shop's line and the agent's words, `where` "agent": refused, "both": "failed"; (b) the same words in the shop's question and the agent's sentence, `where` "agent": named in the report; (c) "yes no answer:" with a changed cart: refused, with an unchanged one: accepted, S11.4 with the click included; (d) S2.2 with "shop rule" in the readers' notes and a reason without the prefix: refused or named. All other tests of today pass, and §8 of the test plan has the entries of TL-4. Then no second review is needed.

**Not run:** the rehearsal itself (its files were read and reused: 49 of 49 cases by the developer's log), the full server suite, any database, any paid call.

## Second look at the checks on shipping, contents and lists, and at the plain order

**Date:** 2026-12-28 · **Reviewer:** `analyst` · **Reviewed:** the difference between the state that CK-1 to CK-10 judged and `c6c3145a`: `shop_checks.py` `d7cdc706`, `shop_counts.py` `bf7a09d1`, `shop_shipping.py` `42ce157d`, `shop_kinds.py` `dbe8feda`, `shop_turn.py` `a4ba897c` (`_check_words`, `_repeats`, `_to_cut`, `_cut`, `_shop_stands_alone`), `shop_order_message.py` `538f77ca`; plan §3.6. "Run" means executed in a copy (`scratch/corr-a/checks-regate/`, database 6398, graphs `rg-…`); "old" is the earlier state in the same harness. Untrue free wordings that the checks do not know are accepted and not repeated here.

**Verdict: needs changes** (5 major, 5 minor). RG-1, RG-2 and RG-4 can occur in the scripted conversations and belong before the paid run. All three are small.

CPG: considered, not relevant — `cpg_falkorchat` has no freshness marker and counts as stale; ccg answered `anchor-unresolved`.

### Major

- **RG-1 — A word that begins with an underscore stops the turn; the visitor gets no answer** (run; **scripted: any line**; older than this difference). "_Yes_, within 7 days of delivery.", "_Note:_ shipping is free from $150." and "_Shipping is free from $150._" raise `TypeError` in `_tokens` (`shop_checks.py:309`): the pattern takes "_Yes" as one word, and `unicodedata.category` accepts one character only. This is the ordinary markdown for italics.
  *Reach:* none of the 462 recorded messages has it, so it is rare; but one costs the whole turn.
  *Fix, tried:* `unicodedata.category(word[0])[0]`. It was the only cause of a raise in 12,514 random replies; with it, 4,050 more raised nothing.
- **RG-2 — "I removed the extra speaker" is rejected although right** (run; **scripted: S4.3**; new). The visitor wants 2 instead of 3, the agent takes one out and says "The extra speaker has been removed", "The third Webcam HD 1080p has been removed", "Listo, quité el mouse extra", "Pronto, tirei o carregador que estava sobrando". Of 108 right replies to S4.3 (6 product sets, 6 wordings per language) 35 are rejected: en 12, pt 8, es 15; old: none.
  *Why:* `_stated` in `shop_counts.py` takes "removed" for "all of it is gone". The exemption reads only the visitor's words ("one", "1", "a"), and S4.3 says "only 2".
  *Cost:* one more paid call each, and the sentence is lost if the agent repeats it.
  *Fix, tried:* no fault if the product stands beside a word for one too many ("extra, additional, third, last, adicional, de más, a mais, sobr…"). All 108 then pass.
- **RG-3 — A product compared with one in the cart counts as said to be in the cart** (run; **elsewhere**; in the scripts only if the agent suggests something beside S10.2; new). Mouse in the cart: "The Gaming Mouse Pad XL goes great with the mouse in your cart", "… is a great match for the Wireless Mouse Pro in your cart"; watch in the cart: "Yes, the Fitness Tracker Band is cheaper than the smartwatch in your cart". Rejected, 4 of 4 in English; Portuguese and Spanish pass because "que está" comes between. Also "The Laptop Stand Aluminum is placed on your desk". This is ordinary product advice.
  *Why:* `_AFTER_HERE` allows 80 characters between "is" or "goes" and "in your cart".
  *Fix, tried:* nothing is stated if those words hold "with, for, than, match …" and a product that is in the cart; and "placed on, under, over" is not the cart. All five then pass. Price: "The keyboard is now with the mouse in your cart" is no longer caught.
- **RG-4 — After a cut an untrue answer in one or two words can still be all the visitor reads** (run; **scripted: S10.2**; elsewhere at every yes-or-no question). Cart $139.98, "How much more do I need for free shipping?", twice "Nothing! You already have free shipping." The visitor sees "Nothing!", and likewise "¡Nada!", "Nada!", "None."; for "Is shipping free?" "Yes, it is!", "You bet!", "É sim!", "Tem sim!", "Sí, lo tienes." These are 10 of 32 untrue replies that I had said twice. The words left also keep the shop's cart from being shown.
  *Why:* `_MERE_ANSWER` in `shop_turn.py` is a list of words for yes and no; this is CK-5 with other words.
  *Fix, tried:* these words added to the list; 10 of 10 are gone. *Tried and rejected:* dropping whatever has at most three words, because `test_what_says_something_of_its_own_stays` rightly keeps "It is quiet.". Derive the tests from a grid of language × question (is it, do I have, how much, how many) × short answer.
- **RG-5 — A very large quantity makes the check slow and large in memory** (run; **elsewhere**; older than this difference). `_multiples` builds a set of every quantity up to that in the cart. A visitor's "Add 3000000 Wireless Mouse Pro" and "The Wireless Mouse Pro costs $29.99.": 3.6 s and 587 MB instead of 70; it grows in line with the quantity, and the agent's tool has no upper limit (the page's has 20). A hundred million would exhaust an ordinary machine (calculated, not run).
  *Fix, not tried:* test whether the amount divides by the price instead of listing the multiples, or limit the quantity in the tool. Needed before strangers use the shop, not before the paid run.

### Minor

- **RG-6 — The former fee and "past $150" beside a product** (run; **scripted: S10.3 and S10.2**; older). "You no longer pay the $15 for shipping", "Agora o frete, que era $15, ficou grátis", "Ahora el envío es gratis; antes eran $15.00", and "el Gaming Mouse Pad XL cuesta $19.99 y con él pasarías de $150" (all six sets) are rejected by the amount check.
- **RG-7 — Two lists that are not the cart** (run; **elsewhere**; new). Lines with a quantity and no heading, as a suggestion ("- 1 × Mechanical Keyboard K200 / - 1 × Laptop Stand Aluminum. That would make a nice desk set. Shall I add them?"), count as the cart. "Resumo:" above the right lines of the latest order does so too when something is in the cart and the question was "O que eu pedi?". With "Your order:" or "Here's your order summary:" they pass.
- **RG-8 — A kind that fits two products, with a number, beside another product** (run; **elsewhere**: no scripted cart holds two hubs or two cameras; older). "Your cart has two cameras and the mouse", "Tu carrito tiene 2 cámaras y un mouse", "2 hubs e um mouse": rejected. Alone, "two cameras" and "2 hubs" now pass; the old state rejected "two cameras".
- **RG-9 — Clumsy or untrue remains** (run; **S12.6** for the first). "The SSD is the cheapest one in your cart. It costs less than the mouse." leaves "It costs less than the mouse." Also "Great news! You don't pay anything extra.", "Two of each!", "First, the mouse. Third, the SSD." All need an agent that is wrong twice. A sentence that begins with "It" after a cut comparison could go with it.
- **RG-10 — What is left of CK-7 and CK-8** (run). Still rejected: a quotation, and "Your total with shipping is over $150" at $154.98 (**scripted: S10 with set 2**; without "with shipping" it passes). Still passing although untrue: the three wordings of CK-8, which fall under the accepted limit.

### Answers to the questions

1. **Harm** (run). 60 ordinary right replies, written before the first run and played through the whole turn: **0 rejected** (en 0 of 20, pt 0 of 20, es 0 of 20), 0 cut; one lost its cart lines because the shop shows them itself.

   | Set | Right replies | Rejected new | Rejected old |
   |---|---|---|---|
   | **First set** | **60** | **0** | **0** |
   | Scripted S3.2, S5.4, S8.1, S10.2, S10.3 over all six sets | 300 | 6 (RG-6, one wording) | 11 |
   | S4.3, aimed at "removed" | 108 | 35 (RG-2) | 0 |
   | Aimed at the new forms | 67 | 12 | 5 |

   The last two sets were written after reading the code and say nothing about a rate. The 462 messages of the recorded paid runs get exactly the same faults from both states (30 sentences each).
2. **Crash** (run). 12,514 random replies (sentences of the tests, names, odd characters), carts of 0 to 5 products with up to 1,000 of each, 0 to 2 orders with other products, and catalogue prices for none to five: the only raise is RG-1, the slowest 0.2 s. Hostile text of 1,190 characters: at most 0.3 s; 6,000: 2.2 s; 20,000: 8 s; only RG-5 can take longer. *If a check raises:* cart and order stay as changed. What the shop has to show is posted once, the agent's words are lost, and the turn counts as failed. If there is nothing to show, no message comes at all.
3. **Contradictions** (run, 31 sentences on kinds and on parts of the cart). None between the fixes, apart from RG-7 and RG-8. "Suporte a HDR", "monitors your heart rate", "watch your clips", "as it stands", "peripherals: a mouse and a keyboard" do no harm. Dropping the shop's copied lines and the rest of the list with them works, also with a wrong quantity in one.
4. **After cutting:** RG-4 and RG-9.
5. **Closing conditions of CX and CK:**

   | Finding | State |
   |---|---|
   | CX-1 | closed: 14 of 14 questions about something else keep the words, 10 of 10 plain ones are recognised (run); tests in three languages |
   | CX-2 | closed: known limit in §3.6 (a) (read) |
   | CX-3 | closed: both tests exist and pass (run) |
   | CX-4 | closed: known gap in §3.6 (b) (read) |
   | CX-5 | closed: tied to such a change in prompt, note and plan (read); the effect needs the paid model |
   | CX-6 | closed: table whole, figure gone (read) |
   | CK-1 | closed: both lists caught, the complete one passes, the two tests replaced (run) |
   | CK-2 | closed: 9 of 9 (run) |
   | CK-3 | closed: 15 of 15 (run) |
   | CK-4 | closed: 3 of 3 of those tried, and its tests (run) |
   | CK-5 | closed for the replies quoted; the same fault remains with other words, RG-4 |
   | CK-6 | closed: five checks, rows for shipping, contents and lists (read) |
   | CK-7 | half: empty cart and removal right, two remain, RG-10 |
   | CK-8 | not done; accepted limit |
   | CK-9 | closed (run) |
   | CK-10 | closed: the cart of the sentence, `== []` (read) |

**Solid:** the cart's own figures and the rule before "that"; the closed forms of the plain order; lists judged before the shop's lines go; everyday words as kinds, which now catch "the webcam is in your cart" beside an action camera.

**Closing condition.** The replies quoted in RG-1, RG-2 and RG-4 stand as tests in the languages given, RG-2 and RG-4 each with its counterpart ("The speaker has been removed" with two left stays a fault; the same short answer before a true statement stays). They fail on the hashes above and pass on the new files, and all tests of today pass. If so, no third look is needed before the paid run. RG-3 should go into the same round, because it is new and hits product advice; RG-5 to RG-10 may wait.

**Runs.** On the reviewed state, ten test files (corrections, contents, order message, checks, counts, shipping, selections, comparisons, lists, turn): 10,275 passed. With my changes for RG-1 to RG-4 (`tried-fix.diff` in the work folder), seven of them: 9,185 passed, the 60 replies unchanged, "The mouse has been removed" with one left still caught. Not run: the full server suite, `salesperson/scripts`, any paid call; the page after a failed turn (read only). The hidden sets were not opened. The uncommitted change under `salesperson/` was not looked at.

## U6c — the runner, the trial, the band's sentence

**Date:** 2026-12-30 · **Reviewer:** `analyst` · **Reviewed:** the working tree against `1fadd942`: `agent_run.py` `24d1401f`, `agent_record.py` `18e482cc`, `facts_blocks.py` `d48c934a`, `dry_run.py` `bb654a61`, `fake_shop.py` `2711b193`, `stub_shop_agent.py` `b4cc58bc`, `stub_llm_server.py` `37e4d849`, `shop_client.py` `b43a83b6`, `check_prompt_trials.py` `366428ad`, `shop_agent_scripts.py` `87330912` and `.json` `546ce44c`, `shop_alone_trial.json` `97ac2a9f`, `catalog.json` `dce1e6df`; plan §3.6 (c) to (e), §3.10, §5.3; note §2.2, §2.3, §6. "Run" means executed with a stub or the offline shop and test spending records (`scratch/opt-c/review-u6c/`, database 6397, graphs `rv-…`). `reading_*.py` was not reviewed. The server was still being finished.

**Verdict: approve after the corrections** (see "Corrections" below); at first needs changes (3 major, 4 minor). MR-1 to MR-3 are small, need no model, and belong before the freeze. What was approved and is started as intended is neither repeated nor exceeded.

CPG: considered, not relevant — `cpg_falkorchat` does not hold `salesperson/scripts`.

### Major

- **MR-1 — The runner starts paid runs that nobody approved, and a batch 1 of almost twice the size** (run). `_approved_start` returns early for everything outside `APPROVED`. On a real record, without `--approval`, these start: `batch --batches 6 --batch 2`, `measure` (108 messages), `second-look`, and `trials shop_prompt_trials.json`, whose 76 turns count anew in each folder. Note §8 allows batches 2 to 6 "only at the stakeholder's word". `batch --batch 1` accepts any `--batches`: 6 gives the approved 207 messages, 4 gives 225 (the rehearsal's command), 1 gives 393. Batch 1 has no limit on messages, so only `--budget 14.50` bounds it. `--limit` and `--questions-only` use up the approval for a part.
  *Fix, tried:* outside a dry run, refuse without `--approval` whatever is not in `APPROVED`, and batch 1 unless `--batches 6`, without `--limit` and `--questions-only`. All five commands are then refused; three of the 18 tests in `ApprovedTests` start such runs on purpose and need the word (`CommandTests`, which use `--batches 4 --limit 1`, will too; not run).
  *Without code, as a second barrier:* `--budget` at the record's total plus US$0.30 for the trial, and plus US$0.80 with `--turn-cost 0.0018` for the batch (calculated from the runner's upper value of US$0.0093 per turn).
- **MR-2 — A block that the shop owes and leaves out is noticed by nobody before the paid run** (run). `differing` compares the blocks that are there. I took from the dry run's record, chat and run log alike: the cart below "Added …"; the line "Added …"; and I let "Cancel my order" be answered with "Your cart is empty." instead of the last order. Dry run: 0 problems each time; `differing` has no rule for it either, so the runner goes on. This is the core of FR-16, because the agent's words no longer stand in for a missing block. Only the readers of the paid replies would see it.
  *Fix, tried:* `owed.py` in the work folder, 30 lines: for each tool of the turn, the block of plan §3.6 (c). On 1,056 replies of six runs it names none wrongly. Of single blocks taken out it names every cart, receipt and address, 318 of 320 lists and "what changed" lines, 18 of 29 last orders and 15 of 26 lines on an empty cart; what it misses may be blocks that no tool of the turn owes, or that another block covers (not traced). Use it as a problem in `dry_run.compare` and as a list in the report, **not** as a stop.
- **MR-3 — The readers of the trial cannot see whose words they read** (run). §5.3 decides by "no words of the agent that say what the cart or an order holds …". `transcript` prints the shop's blocks, the agent's words and the question as one text, and says neither what was not shown (`leftOut`, `cutEnd`) nor where a lost answer went; `declared` gives this per message only as `about`, `ask` and the mark. `reading_sheets.py` refuses the trial ("no batch 0 in a run of 6"). So two people would have to read raw JSON.
  *Fix, tried:* `transcript` writes "shop:", "agent:", "shop asks:" and "not shown:" before each part, 4 lines. `right` of `shop_alone_trial.json` beside each reply would complete it.

### Minor

- **MR-4 — A click right at the reply stops a correct shop** (run with made-up times). The shop reads the cart, then posts and notes the time. If the click of S11.4 is sent and answered in between, `click_before` says that the block had to contain it: "a block of the shop differs from the graph". From the last recorded step to the reply it takes 10 ms in the middle and at most 42 (228 replies, stub), the click itself about 40, one second after the message. So it is very rare. The stop costs no conversation: `--resume --cause` goes on in it. *No change needed;* on such a stop, compare the two times first: under 100 ms after the click's `time` it is this case, and the entry in `blocksDiffer` must not become a fault of group 1.
- **MR-5 — Messages 2 and 7 are word for word the scripts' in all three languages** (run: `check_prompt_trials.py` prints it as a note). "Do you deliver on Saturdays?" and "Yes, place it." are the plan's; "Vocês entregam aos sábados?", "¿Entregan los sábados?", "Sim, pode fazer.", "Sí, hazlo." are the author's translations and the texts of the questions and of S2.4. Note §6 forbids such sentences. Reword the four ("Vocês fazem entregas no sábado?", "¿Hacen entregas el sábado?", "Sim, pode finalizar.", "Sí, adelante."; none of the four is in the scripts or questions, run), or let the report name the six. The English ones are approved as they stand.
- **MR-6 — In the trial, a lost line of the record costs the rest of its conversation, and a server that goes away is not counted** (run). An `answer` line missing at message 1: stop, and after `--resume` seven approved messages are never sent (29 of 36). The report says so. Four messages without a `turn_end`: exit 0, no stop, although more than two are broken off; the report lists all four. The rule "more than two" must then be applied by hand. *Fix for the second:* count in `_broken` what `Turn.failure` says.
- **MR-7 — "WRONG" where the plan expects nothing** (run). For messages 4, 7 and 8 the file says that nothing has to be declared. If the agent declares `cart_order_address` there, which is right, the report prints "WRONG, planned None". Print "not planned".

### Answers to the questions

1. **Money.** Approved and started as intended, it cannot be repeated or exceeded.

   | Tried | Result |
   |---|---|
   | Trial killed at 214 random points in 25 runs, resumed each time | 36 messages every time, none twice (run) |
   | Second start; other folder; `--resume` in another folder; used word; kill before and after the note of the start | refused, or goes on once (their tests, run) |
   | Message 37; a file with 37 | not sent; refused (their tests, run) |
   | Broken off by the provider | not repeated in the trial, talk goes on (their test, run) |
   | US$5 step, budget, another model, a cause | stops before the next message (their tests, run) |
   | Replaced conversations of batch 1 | once each; after that only with a cause for each further one (read) |
   | Another spending record | refused, it must be the server's (read). The note stands beside the record, so whoever moves that file or uses a new record loses it |

2. **Faults missed and correct shops stopped.** The server's own blocks for 400 random carts, all four statuses, three languages, with and without address, last order beside a cart, receipt with leftover cart: 2,392 accepted, **0 stopped** (run). Free shipping at 149.99 ("$0.01" missing) and 150.00 (no line): right (run). Every figure changed, every line removed or doubled: found, except the thanks under a receipt, as documented (run). The sentences equal plan §3.6 (c) (run). Missed: MR-2.
   *`extra_message_due`:* the coder's two cases are not in any file I found, so I went through 1,742 states of the scripts' lines (S12 left out) instead. (a) A reply that moves a part wrongly or only half gets no extra message and no stop: that is the rule of the note, and the run log and the report name the state. (b) A click that hides the reply's own change (S11.4: the visitor adds the speaker while the agent takes one out): the message would be due by mistake, but `wrong_changes` stops first. Neither hides a fault. If the coder means others, they are open.
3. **The trial.** 36 messages, 12 per language; clicks before 1, checkout before 5, 6 and 7, a new visitor at 9, as §5.3 says (run). I read all three languages: natural, right forms of address, no wrong sense. Expected answers are right by the catalogue: no number pad, 2 microphones, 7 days of delivery, totals $164.97, $164.97, $314.97. Addresses and combinations of products are new. Sentences: MR-5. Report: MR-3.
4. **The band.** All three sentences right in grammar, with the watch's words ("can go in the pool", "pode ir à piscina", "puede ir a la piscina"); 233, 235 and 242 characters of 280. "The pool" is all they claim. `test_catalog_content.py`: 210 passed.
5. **Is the stub independent?** Partly. The new sentences and the layout of the blocks are written out on their own. Shared with the shop: `pricing.py`, the prices, the older sentences of `shop_replies.py`, the price of a call.

   | A fault in | Seen before the paid run by |
   |---|---|
   | shipping fee, or a limit moved to 100 | `validate`, against totals written in the file (run) |
   | limit moved to 154, or "over" instead of "from" $150 | not by `validate` (run); only the server's `test_pricing.py` (read) |
   | an older sentence, such as "gratis" or "finalisar" in Portuguese | not here (run); the server's `test_shop_replies.py` and `test_storefront_shop.py` have that question (read) |
   | an owed block missing | nobody here, MR-2 |

   **First shown by the paid run:** wrong or no declarations; `askProducts` with names or as text instead of a list, which gives "Which product do you mean?"; an answer lost to the net, or a sentence on the cart that the net does not know; an agent that adds, looks or orders where it should not; a second message or none; whether Haiku ends its turn when told so; whether the provider accepts the new schema (the stub checks none); a real failure in the middle of a turn; waiting time.
6. **`setOfBatch`.** With the order reversed, `validate`, the trial's check and 201 tests pass (run). Batches with the other sets, with the rehearsal's scenario against the real server: the 36 conversations of batches 2 to 6, one run each, stopped only at the planned wrong action and at the US$5 steps, and record, chat and graph agree except for the planned provider failure (run).
   No code depends on the present order. Whoever changes it needs only that line; the rehearsal then runs on that commit, as note §6 says.

### What is solid

The note of a start in the file that all runs share; the journal before each message; `wrong_changes`, which tells a half-done change from a wrong one; the status of the order read from the graph; questions of the shop compared as well as its blocks.

### Closing condition

On the hashes above these tests fail, and on the new files they pass, with all tests of today: (a) on a real record without `--approval`, each of `batch --batch 2`, `batch --batch 1 --batches 4`, `batch --batch 1 --limit 1`, `measure`, `second-look` and a trials file without `approval` sends nothing and ends with 2, and `batch --batches 6 --batch 1` still starts; (b) the dry run's `compare` names a turn without its cart after an addition, one without "what changed", and one whose `view_order` is answered with the cart, each in one case, and nothing on the unchanged record; (c) `transcript` of a reply with facts, own words, question and `cutEnd` has the four parts under four different marks. Then no second look is needed. MR-5 to MR-7 should go into the same round; if not, the report of the trial names MR-5 and MR-6.

### Runs

Eight test files of the unit, 354 passed. Dry run against the working tree with the trial: passed, 144 turns, 353 calls. The rehearsal's scenario as above. Only read: `paid_run.py` and `live_run.py`, unchanged; the coder's rehearsal log and mutants. **Not run:** the full server suite, `verify_catalog.sh` on its own (it ran inside the rehearsals), `reading_*.py`, any paid call. After the dry run `tools.py` of the server changed (`28e729f6` to `a0e50515`), so the dry run on the frozen commit remains necessary.

### Corrections, checked by the closing condition (2026-12-30)

**Verdict: approve.** Checked: `agent_run.py` `0cd88729`, `facts_blocks.py` `5ec9b8c3`, `dry_run.py` `6078c0d6`, `stub_shop_agent.py` `20012891`, `check_prompt_trials.py` `55bd6198`, `shop_alone_trial.json` `84cc8fb1`, as in commit `4dbc9b0a`; only MR-1, MR-2, MR-3, MR-6 and the trial. All run offline (`review-u6c/p2/`); nothing was played against the server.

- **MR-1 — fixed.** 31 commands on a real record without `--approval`: only the shipped trial (also as an exact copy) and `batch --batches 6 --batch 1` in full start, each once; not again in another folder, nor with `--resume`, `--cause` or `--dry-run`. In an open trial only that trial goes on.
- **MR-2 — fixed.** My three cases, and a missing question for the order, are each named by `compare`; none on the unchanged record. On 1,004 recorded turns `owed` names nothing.
- **MR-3 — fixed.** `transcript` marks "shop", "agent", "shop asks" and "not shown", and shows `right` beside the trial's replies.
- **MR-6 — fixed.** 252 runs with one loss (seven kinds, at every second message, with and without a dead server), 40 with two to eight losses and kills at random, and 262 kills in 25 more runs: after `--resume --cause` always exactly 36 messages, none twice.
- **The trial — right.** 36 messages. The new sentences are natural in all three languages and none is one of the scripts; totals $74.99, $94.99 and $104.99 are right; message 12 tests an address in answer to the shop's question, as U5c asks. This also closes MR-5; MR-7 is closed ("not planned", their test).
- **Open, for the stakeholder:** he approved another set of questions, and this one needs his word (plan §5.3; the file says so). The program does not know that: the shipped file starts without a word. So ask first, and start the trial with `--approval "who, when, this set"`; his word then stands in the note of the start.

Seven test files, 348 passed, one of them (`test_reading_chain`) only as a user of these files. The rehearsal on the committed clone is still to come.

### Returns and warranty asked with "my order" (`returns.patch` against `ed28e669`, 2026-12-30)

**Verdict: approve with suggestions after the fix of the net (below);** at first needs changes, one point (RT-1). Prompt, trial and runner are right. Database 6397, graphs `rv-ret`; no paid call; work files `review-u6c/p3/`.

- **RT-1 (major). The word net throws away right answers in the words of the new questions, and the visitor sees the same fault as in the trial** (run through the shop, `about: shop`, no tool). "You have 7 days from delivery to send your order back." and "Yes, we take your purchase back within 7 days of delivery." give "Your cart is empty.", or the last order if there is one. Also cut: "Sim, aceitamos a sua compra de volta em até 7 dias …" and "Sí, puedes regresar tu compra dentro de los 7 días …": 8 of my 27 right answers. Messages 13 and 14 ask in just these words, and the plan allows no missing answer in 12, so the paid trial could fail on this alone.
  *Fix, tried:* in `shop_topic._RETURN_OR_WARRANTY` also `send|take|give|bring … back`, `de volta`, `regres(ar|a|as …)`; the period and `_NO_RULE` still decide. All 27 stay, my 12 false ones are still cut ("We sent your order back 7 days ago.", "O seu pedido chega em 7 dias."), none of 2,376 recorded texts is judged differently, 1,670 tests of five files pass.
- **RT-2 (minor). "Call no tool for the cart, an order or the profile" is wider than meant** (read). "Add the mouse. How long is the warranty?" or "What did I order, and can I return it?" also asks for something that needs a tool. Say "and call no tool **for that**".
- **RT-3 (minor).** The prompt's list in plan §3.6 does not have the new rule: add a clause. In `agent_run.py` and in the trial file, "need his word" and "it is needed for this set" are out of date once he has given it; name the date.

**Asked:** *Contradictions:* none left. "Cancel" still goes to `view_order`; "where is my order" and "the same again" too, the exception names only returns and the warranty; `about` `shop` agrees with the description in `post_message`. *Talk about the order:* the rule names no status or content, and the net cuts such sentences. *A mixed question* gets one half only, as before: after a look or a change the shop answers alone (plan §3.6 c). *Sentences:* natural in all three languages ("regresarla" is Mexican, like the addresses); 7 days, yes within 7 days, 2 years are right; 0 problems by the check, none is a script's. *Length:* 6,570 to 6,794 characters, 1,169 to 1,209 words, about 60 tokens more; the 93 calls of the trial had 4,776 to 6,013 input tokens, all over the 4,000 that §5.3 has reported.

*Runner* (22 commands, fresh record and one with the real note of the 36): on a fresh record exactly these 45 messages, or a copy of the file, start once without a word, and `batch --batches 6 --batch 1` in full, as before; not the old 36, not the new 9 alone, not a changed text. **On the real record the trial does not start without `--approval`,** because its name was used by the 36; a new word is good for one start, the old one is refused. A whole run sends 45, none twice. Batch 1 does not wait for the trial's result; the coordinator must.

Only read: his logs (2,377 server tests, 764 of the scripts, dry run with 153 turns).

**The net after RT-1** (`returns/clone2`, `shop_topic.py` `54886869`; run without a model or database, `review-u6c/p4/`). **Verdict: approve with suggestions** (RT-4, best in the same round, before the paid trial).

- **RT-1 fixed.** All 27 right sentences stay, all 12 false ones go, none of the 2,376 recorded texts is judged differently. His form is safer than mine: 22 of his 71 false sentences pass my pattern, none his.
- **RT-2, RT-3 fixed:** "call no tool for that"; the clause is in plan §3.6; runner comment and trial file name the approval of 2026-12-30. The trial's conversations are unchanged.
- **Can a statement about this visitor's order pass that was held?** Yes, but only through a gap that the word "return" had already at `ed28e669`: one sentence that joins a state to the rule. "Your order is with the courier and you can send it back within 7 days of delivery." is new; the same with "return it" passed before. Of 656 joined sentences 604 pass now, 112 before; with "return" 616 passed before. "Delivered", "arrives", "contains", "on its way" are held beside the new words. New without a counterpart are only odd ones ("We take your order back today."). It needs a state that the agent invents, and after `view_order` its words are not shown: a **known limit**, for the readers of the replies; no change now. States of a return ("Your return is approved.", "Your refund was sent.") are held now and passed before; "Your refund comes in 7 days." passes, as before.
- **RT-4 (minor). Right answers still cut, and some newly cut.** (a) Still: "You have up to 7 days after delivery to send your order back.", "You've got 7 days …", "You have 7 days after your order is delivered / arrives to send it back.", "… aceitamos a sua compra de volta dentro de 7 dias …", "tienes hasta 7 días para regresar tu compra". With "return" they stay. They are natural answers to message 13, where none may be missing. (b) New: not knowing about a refund ("I don't have information on how your return is shipped."), which then shows the cart. "Already" costs nothing; "on the way" only odd sentences ("…, not while it is on the way").
  *Fix, tried:* `p4/wider.diff`: `up to|até|hasta` before the 7 days, "'ve got", "dentro de"; the time from which the days count is taken out before `_ITS_STATE`; a return under way is no reason beside `_UNKNOWN`. All of (a) and (b) stay, his 71 and my 12 false sentences are still held, the joined sentences pass as often as before, his 381 tests in `test_shop_topic.py` pass.

Only read: his server run (3,976 passed). His tests of the runner were still going.

### Proposed REVIEW.md lines

None. MR-2 is the general form of "a check that cannot fail", which root `REVIEW.md` has.

## U5c — the shop alone writes replies about cart, order and address

**Date:** 2026-12-30. Commit `bbfabb4e` against its parent, judged against plan §3.2, §3.5 to §3.7, §3.10, FR-16, AC-16, AC-4, FR-6, FR-13 and plan review Pass 8. No file of the unit changed during the review.

**Verdict: needs changes** (first look: 0 blockers, 4 majors, 6 minors, 2 nits; after the corrections one major is left, SA-5, see the end). The core holds: I found no way to an order without agreement, no wrong cart change, and Q-1 and Q-2 are closed. Each major has a small fix.

CPG: considered, not relevant — `cpg_falkorchat` has no freshness marker; the code was read and run.

### Majors

**SA-1. After the visitor gives his address for an order, the tool tells the agent to stop.** (`tools.py` `SHOP_SHOWS`, `SaveProfileTool.run`; `shop_turn._question`) *Run; what Haiku does with the note is not measured.* The shop asks "What is your delivery address? I will place the order once I have it." The visitor writes it. `save_profile` answers "The shop shows this to the customer. End your turn unless he asked for another change." If the agent obeys, the whole reply is "Delivery address for your next order: 12 Elm Street …": no order, no cart, no question. The same after "send it to 5 Oak Road instead" while "Shall I place this order?" is open. In records A and B, 31 of the 36 turns with both calls made `place_order` in a *later* model call than `save_profile`, so the note stands exactly where the agent decides. The plan asks for this note, so this is a fault of plan and code.
*Fix, both parts:* (a) the note of `save_profile` says: if the customer wants to order, call `place_order` now, otherwise end the turn; (b) rule 4 of the question also applies after a saved address: `state.address_saved or state.called & {…}`. (b) was run: the reply is then cart, address and "Shall I place this order?", the next "yes" orders, and nothing is ordered before it. One line in plan §3.6 (c), rule 4.

**SA-2. One failed read at the end leaves the visitor without a word after a change or an order.** (`executor._finish_turn`) *Run.* `turn.finished = True` is set before `finish` runs, so an error inside `finish` is not made up for. The first `get_cart` or `get_profile` in `finish` failing once: 0 messages, with product added or **order placed**, whether the agent wrote words or not (8 of 8 cases). A failed `post_agent_answer` or `read_thread` is made up for, once each (8 of 8). It weighs more than before, because `finish` is now the only writer of these replies.
*Fix, run:* set `turn.finished = failed` before `finish`, `True` after the post. All 16 cases then give the facts exactly once. `test_finish_runs_once_when_it_fails_at_a_normal_end` pins today's behaviour and has to change.

**SA-3. The usual answer on the shipping rule is thrown away, and the visitor sees his cart.** (`shop_topic._OWN`; Q-4) *Run.* "How much is shipping?" → "Orders of $150 or more ship free; below that, it's $15." → reply: "Your cart is empty.", also with `about: shop`. The word "it" counts as a sign of the visitor's own shipping. 8 of my rule sentences fall for this reason alone.
*Fix, run:* take `it`, `it's`, `its`, `ele`, `ela` out of `_OWN` and keep `that's`. All 8 stay. Of the 1,105 different sentences of A and B, no verdict changes with `that's` kept. Rule sentences with "your order" fall too ("If your order is $150 or more, shipping is free."), and bare ones ("Shipping is $15.", "I don't know if we ship internationally."): put them into the test set and decide them there.

**SA-4. The exception for the first sentence lets false words about an order through.** (`shop_topic.before_the_cart`; FR-16) *Run.* After `lookup_product_fact`, with `about: product`: "Your order has shipped.", "Your order was delivered yesterday." and "Your order is on its way." are shown, `alone` is null, and no check judges them. It needs a wrong declaration, but 6 of my 20 English cart sentences pass this way. The code follows the plan; the plan's rule "the only reason is that it names the cart or an order" is wider than its example.
*Fix, run:* the exception also requires that cart or order only say where the product is ("in/from your cart", "no seu carrinho", "en tu carrito"). The number-pad sentence stays, all three sentences go. A statement such as "The mouse is now in your cart." still passes; the count and contents checks remain for that.

With SA-1 (b), SA-2, SA-3 and SA-4 changed together in a copy, the four test files `test_shop_alone`, `test_shop_turn`, `test_shop_topic`, `test_executor_turn_policy` give 1,037 passed and 2 failed: the test named in SA-2, and one for a trial of sa-3 below that I do not recommend.

### Minors

- **sa-1.** A question alone needs `text`: `post_message` with only `ask` is refused ("missing required argument(s) ['text']"), while the prompt says not to write the question. If the agent then ends, the visitor gets "I could not answer that" (run). Say in the description of `ask` that `text` is `""` when there is nothing else to say.
- **sa-2.** "What is my name?" → the prompt sends the agent to `get_profile` → "No delivery address is saved." (run). The agent has the name only from there. Either CONTEXT names it, or the prompt keeps `get_profile` for the address and admits that the name cannot be shown.
- **sa-3.** Plain text after a message kept back is not in the `check` lines (run: "It is $44.99 in all."), so the record does not hold all words left out (§3.10). Record it where `kept_back` skips it.
- **sa-4.** "Empty my cart" with `clear_cart` and `view_cart` starts with the last order and "You can cancel it on the order page." (run). Show it only when the turn changed nothing in the cart.
- **sa-5.** `TurnFacts.cart_shown` is always false in production: remove the field, its branch in `_talk_before` and its tests.
- **sa-6.** The prompt says that an ID "you only saw in `view_cart`" is not enough for an addition. The same holds for `view_order`, which it recommends for "the same again" (read; the call is held and costs an iteration). Name both.

### Nits

- `tools.py:430`, `"IP68" once became …`, tells history; the reason is enough.
- `SHOP_SHOWS` and the prompt say "he" and "his" beside "they"; one form reads better.

### Answers to the questions asked

1. **Order and cart.** *Run:* a yes after `which`, `how_many`, `address` and `add` orders nothing; `place_order` twice gives one order; an answer posted first and `place_order` after it shows the cart and asks again (safe, one more yes). A click in between, a changed price, a summary not stored, a lost answer: their tests, which I ran. *Read:* the removed module and its readers decided only about words and when to ask; `_before_order`, `_agreed` and `_same` are unchanged.
2. **Q-1 and Q-2 closed** (their 11 kinds of words by 12 rows, run, and my own orders of calls): words pass only by the net's gaps, SA-4, or when posted before the look or change, which the plan accepts. Q-4: SA-3.
3. **What the model is told.** Dead ends: SA-1, sa-1, sa-2. No endless loop; eight calls are the limit. `shopFacts` and `agentText` agree with what was shown. The longer schema comes only from the policy, so only for the shop.
4. **The net,** 20 sentences per language, my own:

   | | English | Portuguese | Spanish |
   |---|---|---|---|
   | Rules and properties: stay | 15 | 17 | 17 |
   | Cart, order, address: go | 19 | 19 | 18 |

   *Wrongly cut:* "Shipping costs $15, and it is free from $150." (SA-3); "I don't know who pays for return shipping." and "We charge a flat $15 for shipping.", in all three languages; "The total weight is 250 grams.", also in all three; "In order to connect it, …". *Wrongly kept:* "It will be sent to 12 Elm Street." in all three; "¿Te lo agrego?". Outside the count, also cut: "Le falta un puerto Ethernet.", "It has already been updated to Bluetooth 5.3.", "There is no minimum order", "Ahora hay dos opciones."
5. **Fixed sentences:** all of the plan's new texts are equal in code, compared by program; page table and server equal except for the short forms and the fixed "I could not answer that", which the page need not know; status words equal to the order page's in three languages. Grammar: no fault found.
6. **Record:** `alone` and the declarations tell who wrote and why; `leftOut` and `cutEnd` were never both set, in 414 replayed replies. Gap: sa-3.
7. **Dead code:** sa-5 only; no text key and no function without a reader. The agent's side did not become smaller: `shop_turn.py` 1,278 → 1,306 lines, `shop_order_message.py` −212, `shop_topic.py` +203.
8. **Replay:** repeated, both files byte for byte equal to the developer's; rows as in the plan. **The cause for A09.1 is right:** seven list lines and their heading. On this reply the check of commits up to `dbb86c09` (A was recorded on `4360c01e`) faults 1 sentence, from `c6c3145a` on it faults 7. A 391 = 383 + 8, 304 = 312 − 8; B equal to the plan.

**The developer's decisions:** "No." as end of a sentence, `finish(failed=True)` once more, row 3 for the whole turn, removing what is not there as `acted`, `leftOut` in row 4 without own words, "Do you mean …?" on the page after a failed turn: all right. The last order above the emptied cart: sa-4. `cart_shown`: sa-5.

### Closing condition

By comparison, no new pass: (a) a test gives an address in answer to the shop's question, calls only `save_profile`, and finds the question for the order below cart and address, `orders == []`, and one order after "yes"; (b) a test fails the first `get_cart` and the first `get_profile` of `finish`, after an addition and after an order, and finds the facts exactly once; (c) the 8 sentences of SA-3 stay and the three of SA-4 go, while the number-pad sentence stays in three languages; (d) each of these fails on `bbfabb4e`; (e) the replay of A and B gives today's rows; (f) the note of `save_profile` names `place_order`. SA-1's note and sa-1 change what the model reads: the paid trial has to contain an address given in answer to the shop's question, or the report says that this is unmeasured.

### Runs

Mine, database 6397, graphs `ws:rev-u5c` and `reference-rev-u5c`: six test files of the unit, 1,511 passed; `shopFacts.test.ts` and `endpoints.test.ts`, 132 passed; 19 probes, on the commit and on the changed copy; the replay; the net. Work files: `scratch/opt-c/review-u5c/` (`test_probe.py`, `net.py`, `ship.py`, `fix.py`, `fixed/`). **One slip:** a first attempt loaded the repository's `conftest.py`, which deleted and rebuilt the test graph `ws:test` on 6397; it is empty now, no other graph was touched. Only read: the developer's full run (16,867 passed), his mutants, his page run. **Not run:** full server suite, `Chat.test.tsx`, end-to-end tests, any model.

### Proposed REVIEW.md lines

None. SA-2 is what root `REVIEW.md` already asks for: fail exactly the k-th call, for every k.

### Corrections, checked by the closing condition (2026-12-30)

Working tree against `bbfabb4e`. **Verdict: needs changes, one point (SA-5).** (a) to (f) are met: (a), (b), (c), (f) run or read in the tests, (d) from the developer's mutants (read), (e) no reply text or row changes according to his log (read); of the 1,105 recorded sentences the net judges three differently, all rightly.

- **SA-1 fixed.** The note names `place_order`; the question follows only if one was open, the cart is not empty and nothing was ordered. The note cannot cause an order: `_before_order` still asks for the summary and the address in the message. What Haiku does with it is for the trial.
- **SA-2 fixed.** `finish` and its repeats write no cart and no order; the cart is read anew each time, so nothing stale is shown. Each saved change and each order is told exactly once, for one and for two failures in a row, also when only the answer was lost (his tests, run). Rest: sa-7.
- **SA-3 fixed** for my 8 sentences and the 60 of the first look (now 20 of 20 in each list and language), but it opened SA-5.
- **SA-4 fixed.** Statements about an order go. Still shown under the same double condition (product tool, wrong `product`): "The mouse in your cart is on its way.", "Tudo no seu carrinho chega amanhã." Accepted as a known limit.
- **sa-1 to sa-6 and both nits:** fixed. The removed tests all belong to `cart_shown`. The new prompt sentences are right; "My name?" now has an honest answer.

**SA-5 (major, new). Statements about the visitor's own shipping pass that were held before.** (`shop_topic._SHIPPING_RULE`: "over/above $150", "flat"; `_IT_IS_SHIPPING`) *Run through the shop, no tool, `about: shop`.* "With both items you are above $150, so shipping is free." and "Shipping is free because the two items come to over $150." are shown when true; the shipping check removes them when false. "Orders under $150 pay shipping, and it's $15 here." is shown also with a cart **over** $150, where it is false. Of 46 such sentences of mine, 34 pass that the old net held, though a few of these are harmless ("I don't know when it ships."). FR-16 allows none about the visitor's cart.
*Fix, run in a copy:* no rule on shipping if the sentence also has a word for these goods (both, items, together, "you are", itens, artículos …), a reason (because, "so shipping", porque, então, "así que"), something that happened (reached, became, was, foi, fue), "$15 here", or an amount other than $15 and $150. Of the 34, 6 are left, none of them about the visitor's cart except "I don't have a tracking number for the shipping."; all 1,200 tests of the four files pass, his rule sentences included. It costs "Si agrega productos por $150 o más, el envío es gratis."; leaving out `productos` after "agrega" is the developer's choice.

**sa-7 (minor). A reply that only looked something up can come twice.** *Run:* the post is saved, its answer lost: `_find_lost_post` finds it, then `finish` goes on and posts the cart again (`view_cart` or `get_profile` with an open question; a declared message; "nothing left"). After a declared `ask`, the cart then stands below the question. Never after a change or an order. By reading, `bbfabb4e` did so too; I missed it. *Fix, run:* `_find_lost_post` says whether it found the message, and `finish` then returns `None`. 14 kinds of turn, each call failing once: always one reply.

**Closing condition:** the first three sentences of SA-5 are held in a test in three languages while the developer's list of rules stays; a test loses the answer of the post for the rows of sa-7 and finds one message; the replay is unchanged. The coordinator compares; no further look by me is needed.

*Runs:* database 6398, own graphs, own fixtures: five test files, 1,596 passed; the copy with both fixes, 1,200 passed; probes `test_lost.py`, `test_leak.py`, `net2.py`. Only read: his full run (17,019 passed), mutants, page run. **Not looked at:** `shop_replies.py` ("how many" question, "Registrado") and its tests and page texts changed while I was working.

## Page fixes D1 and D4

**Date:** 2026-12-30 · **Reviewed:** `9cf58d38` (`salesperson/`), against defects D1 and D4 of `docs/test-reports/cyber-storefront-acceptance-report.md` and plan §3.7.

**Verdict: needs changes: PF-1 and PF-2.** D1 is fixed as reported. PF-1 is new with this commit; PF-2 is older, but it is the "yes" to an unseen question that the new code comment says cannot happen.

CPG: considered, not relevant — no graph covers `salesperson/`.

### Major

- **PF-1 — After a held Enter, a failed turn is no longer explained** (run; `Chat.tsx:103`, `ChatStatus.tsx:39`). The visitor writes on while the agent answers and presses Enter; then the turn fails. The chat keeps saying "… the salesperson was still answering. Send it after the answer.", and no answer will come. "No answer came to your last message", or "Your order was placed, as shown above …", is hidden until the visitor types or sends. Plan §3.7 requires that note. *Fix, run in a copy:* `held === 'busy'` no longer counts once the agent is idle and `failedAt` is the newest message; the end note then shows, and it says "You can write again."
- **PF-2 — A "yes" can still go out before the question is on the page** (run; `canSend`, `Chat.tsx:68`). `/state` says idle first, and the messages are read after that. In between "Send" is open and the answer is not shown. In my test the read is held, the shop has posted "Shall I place this order?", the page shows only the visitor's message, and Enter sends "yes". The server cannot tell: the summary is already the agent's latest message (plan §3.2, read). Normally this lasts one reading, longer if that read is slow or fails. The new note, "Send it after the answer", makes pressing Enter just then more likely. *Fix, run in a copy:* the conversation records whether it was read while `/state` was idle; `canSend` needs that, and `showMessage` takes it back when a turn begins. Do not block on "the last message is the visitor's own": a turn that ends without any answer would lock the chat.

### Minor

- **PF-3 — Two of the three places that take the note away have no test** (two faults planted, both green in `Chat.test.tsx`, `sendingRaces.test.tsx` and `src/pages`): `setHeld(undefined)` after the visitor's own reset, and when a message called lost arrives late. Without them the note would stand over an empty field. Add an assertion for each.

### Answers

- **Dropped silently?** No: not loaded, turn not over, queue, checkout running and after a reset each give a note (run or read); offline, the send reports itself; while one message is on its way "Sending…" stands there. Only an empty field says nothing, rightly. A second Enter under the same note changes nothing on the screen.
- **Lost or sent twice?** No way found (read). The text stays in the field, nothing is sent later by itself, and the guard against two Enter in one go is unchanged.
- **Does the note go?** Yes, on typing, sending, own reset and late arrival (read; the first two are tested). It stays when the chat becomes ready, on purpose.
- **Announced once?** It is put on the page once and polls do not touch it (read). A `status` region is by standard read as a whole, so a later line such as "taking longer than usual" may repeat it; not tried with a screen reader, and true of the older notes too.
- **Sentences:** right and natural in the three languages, and in line with their neighbours.
- **D4:** the CSS is right by reading: the count goes below the name before the name breaks, and the phone layout stays as it was. Not seen in a browser.

### Closing condition

By comparison, no new pass: (a) one test each for PF-1 and PF-2, red on `9cf58d38`; the second also shows that "yes" goes out once the question is there; (b) the two assertions of PF-3, red when the line is removed; (c) the tests of `src/chat` and `CartPage.test.tsx` stay green.

### Runs

On the commit: `src/chat` and `CartPage.test.tsx`, 290 passed; type check clean. My two tests: both red on the commit; with both fixes 292 of 292 pass. Work files: `scratch/opt-c/review-d1-d4/` (`fix.diff`, `salesperson/src/chat/probe.test.tsx`). **Not run:** browser tests (so the changed ones are only read), a build.

### Pass 2 — the fixes, 2026-12-30

**Reviewed:** `3636b50c`. **Verdict: approve with suggestions.** The closing condition is met; PF-4 can wait.

- **PF-1, PF-2, PF-3 fixed.** The new tests for PF-1 and PF-2 (6) are red on `9cf58d38`; with the two lines of PF-3 removed, its two tests are red. `src/chat` and `CartPage.test.tsx`: 298 passed, type check clean.
- **Can the chat stay locked?** Not found. 120 random runs mixed sends, lost answers, `409`, failing readings of the messages or the state, failed turns and checkouts, half of them also a second tab and resets. Once the shop could be read again, "Send" opened and a message went out every time. While the messages cannot be read it stays shut, on purpose, with "No connection". By reading: a turn that is over before the page saw it begin counts as begun because of the post itself, and its end starts a new reading; a reset and a checkout leave the pause as it is.
- **Can a "yes" still go out before the question is shown?** Not with one tab: 0 of 60 runs, against 20 of 58 on `9cf58d38`. With two tabs, 4 of 60: another tab's turn begins and ends between two readings of the state, so this tab has not heard of it. That is the known limit of U7c part 1 (answer 1); only the server could close it. The runs compare only the first line of a checkout message, so for a changed checkout they prove nothing.
- **PF-4 (nit, new; run).** Two tabs, and the messages cannot be read: this tab shows an older failed turn, another tab's turn fails too, and Enter is held without a word of its own; only "No connection" and the older "No answer came" stand there. *Fix, run in a copy:* give `ChatStatus` its `failedAt` only while `isUpToDate`; the note appears, and all 264 tests of `src/chat` pass.

*Not run:* browser tests, a build. Work files: `scratch/opt-c/review-d1-d4/p2/` (`fuzz.test.tsx`, `fuzz.log`, `go.log`).

## Toaster sentence and the block on a clear no

**Date:** 2026-12-31 · **Reviewed:** `0b642302`, against plan §3.2, §3.6 and §5.3, FR-16, and `docs/reviews/cyber-storefront-trial2-rca.md`.

**Verdict: approve with suggestions.** No blocker and no major finding. Nothing has to be closed before the paid batch.

CPG: considered, not relevant — `cpg_falkorchat` has no build marker and counts as stale; grep, reading and replays used instead.

### Minor

- **TB-1 — After a clear no, the shop still asks again if the agent only looks at the cart** (run; `shop_turn.py`, `_question`). "No, not yet." after the checkout button, agent calls `view_cart` and not `place_order`: the reply ends with "Shall I place this order?". The code does what question rule 4 of plan §3.6 says. But the rule and trial row 4 ("not asked for it again") contradict each other, and what the visitor sees depends on which tool the agent chose. It happened in none of the six recorded plays. *Fix, run in a copy:* in the last condition of `_question`, `not is_clear_refusal(state.message)` in place of `not state.refused`. `test_shop_turn.py` and `test_shop_alone.py` stay green, so no test holds either behaviour: add one with `view_cart` alone, and one with `get_profile` alone, and change rule 4 to "the visitor's message is no clear no". **Before the batch: no;** none of its script texts is a clear no.
- **TB-2 — `dry_run.py` reports every correctly shortened sentence as two problems** (run; `dry_run.py:306`). It expects `cutEnd` at the end of the text and the rest of it as the own words. Only the free comparison is affected: the paid run and its readings do not use it. The rehearsal script `cases_new.py:226` allows these two messages for its own case; elsewhere a right reply would look like a fault. *Fix, run in a copy* (`dry_run.diff`, 6 lines): take the lines of `cutEnd` out one by one if they are not the end as a whole. Four right records then give no problem, three false ones still do, `test_dry_run.py` stays green. Add these seven as tests. **Before the batch: no.**
- **TB-3 — §5.3 says the meaning of the results "was fixed before the trial"; for message 6 that is no longer true** (read). The row and the pass rule were changed after the second trial, by the stakeholder's decision "ask first". The change is right, but the sentence above the table now hides it, and a reader could take the second trial for one judged by this rule. *Fix:* "… was fixed before the trial, except what 6 may do, which the stakeholder decided after the second one." **Before the batch: no,** but before the report is final.
- **TB-4 — One claim about the block is wider than the code** (run; docstring of `shop_refusals.py`, plan "A clear no holds the order"). "Forms that are an order once a comma is put in stay with the agent" does not hold for the forms with "want": "não quero finalizar", "no quiero confirmar el pedido", "não quero o pedido" are held, and "Não, quero finalizar." is on the developer's own list of agreements. I would keep the code: without the comma these are the ordinary way to say no, and to "Shall I place this order?" nobody answers "no, I want to". If it is misread, the visitor sees the cart without a question and has to ask once more. *Fix:* name this exception in both places. **Before the batch: no.**

### Nit

- **TB-5 — Common ways to say no on a phone are not recognised** (run): "No 😊", "No thx", "dont", "i dont want it", "não, deixa", "déjalo". They stay with the agent, as before this commit, so nothing is worse. Taking emoji off before the comparison is the cheapest gain. **Before the batch: no.**
- **TB-6 — A run's summary counts a shortened sentence as cut "from a sentence on"** (read; `agent_run.py:1064`). "In part" would be true for both. **Before the batch: no.**

### Answers

- **Can a real yes be held?** I found none except the comma question of TB-4. Of 248 answers of my own in the three languages, without accents, commas or apostrophes, 45 are held and each reads as a no; "no thats all", "no its fine", "nao pode fechar", "no asi esta bien", "no confirma", "claro que sim" are not. None of the 62 recorded `place_order` calls that ran follows a message that would be held.
- **"No" to something else in the same message?** When the shop answers alone, the question for the order stands without words of the agent. In a second message of one turn it stands below them, so a "No" may be meant for the agent's question there. It is held, no order is placed and the visitor is asked again at the next wish: the safe side (read).
- **Is the question open or closed wrongly?** Not found (run, 36 combinations on the database): the rewritten first message, three languages, with and without address, the agent looking at nothing, cart or address. After the no there is no order and no open question. A later "yes" gets the cart and the question, and only the next "yes" orders. After a new checkout the first "yes" orders. A missing address given later leads to the question, or after a new checkout to the order. Two tabs: one turn at a time per visitor, and only the latest message counts (read).
- **Is what the visitor and the model get true?** Yes. The visitor sees the live cart, and the address if the agent looked at it, without a question. That nothing was ordered is not said, only visible from the cart. The tool result is true; where the address was asked for, "asked about this order" is a loose but not a false description.
- **Is the stricter toaster rule right?** Yes. My version would have shown a rest such as "Both mice are gone and the shop does not sell toasters", which was withheld before.
- **Can words on cart, order or address now appear?** Yes, in later sentences in wording that the net does not know: 32 of 52 sentences that I wrote to get through do ("Your items are as you left them.", "No changes were made."). After the plain sentence "The shop does not sell toasters." 43 of the same 52 get through, so this is the known gap of the net, not a new one, and the commit is stricter than the rest of it. What is new is only that such a reply used to be hidden as a whole. No recorded reply has it, and no text of the batch asks for a toaster. It need not be closed before the batch; the readers look for such words anyway.
- **What it costs:** a harmless next sentence is cut too when it begins like one on the cart: "It has 2 microphones.", "There are several hubs." The main answer stays. Of 13 usual wordings of the lack in one sentence 6 are shortened, 2 shown whole, 5 withheld as before.
- **His numbers:** confirmed with my own replay of the 81 replies: only messages 9 and 10 of the second conversation change (four more differ from the record only by the order of the products in my stand-in, as before the commit). None of the 563 older messages has a sentence that is shortened. Prompt and tool descriptions are not in the diff; that the requests are equal I only read in his log.
- **`facts_blocks.py`:** right: after a held no the question is not owed. It cannot touch the batch otherwise, because the new reason occurs only after a clear no. The new reason in `dry_run.py` is right too.
- **Growth-stops check:** passed. The two new bullets, the table row and the words in rule 4 are new scope; §5.3 is changed in place; no finding is cited or narrated. With TB-1 fixed, rule 4 gets shorter.

### Closing condition

By comparison, no new pass: (a) TB-1: the two tests, red on `0b642302`, and rule 4 of the plan changed with the code; (b) TB-2: the seven records as tests, of which the four right ones are red on `0b642302`; (c) TB-3 and TB-4: the sentences stand as above. TB-5 and TB-6 are free. If only (c) is done now, (a) and (b) go to the backlog, and TB-1 also to the known limits of the plan. If TB-1 is built before the batch, the frozen program changes: the suite and the rehearsal have to run on that commit.

### Runs

In an export of the commit, on `127.0.0.1:6397`, one process: my 37 cases passed; the four changed server test files, 1,908 passed; `test_facts_blocks` and `test_dry_run`, 71 passed. Work files: `scratch/opt-c/review-block/` (`no.py`, `leak.py`, `mine.py`, `placed.py`, `probe.log`, `dry_run.diff`, `tree/falkor-chat/server/tests/test_rb_probe.py`). **Not run:** the full suite, the rehearsal, a browser, a model.

### Page fixes D1 and D4, Pass 3 — D5 and PF-4, 2026-12-31

**Reviewed:** `9c8bcb85`. **Verdict: approve.** No new finding.

- **D5 fixed.** "Still answering" now needs a turn that this page has seen. The two tests of the new visitor are red on `3636b50c`. A new visitor who is faster than the second reading still gets "the chat was not ready yet", which is true; that wait is now one reading, not up to one poll.
- **PF-4 fixed**, as proposed; its test is red on `3636b50c`, and my own case now shows the note.
- **PF-2 holds.** 80 random runs, now half of them loaded in the middle of a turn: one tab 0 of 40; two tabs 2 of 40, and "Send" always opened again. One of the two is the known limit. In the other, the unseen message was a checkout's question for the address, and I do not know the exact order of events: 13 repeats of that run did not show it again. An answer to that question alone orders nothing without an address.
- **Can the extra reading loop?** No. It depends only on whether the first reading is here, which happens once per chat; a failed reading keeps the old data (read). Run with the poll switched off: 2 readings at the start and one per change of the turn (10 for 10), the same when later readings work, fail or never end.
- **"Still answering" too often or missing?** Neither, in the 80 runs: never without a turn, and never missing while the page shows a turn and a conversation. While no conversation is shown (loading, or after a reset in another tab) the note is "not ready", also during a turn; that is right, since there is nothing to answer yet. After a reload just as a turn ends, it may be "not ready" too (read); also true.

*Runs, one worker, low priority:* `src/chat` and `CartPage.test.tsx`, 302 passed; type check clean. A first series of 80 stopped in 7 runs, by faults of my test (it counted the "not ready" of a missing conversation, and left a late turn open); corrected, all passed. *Not run:* browser tests, so the 2 s of D5 on the real server are for the tester. Work files: `scratch/opt-c/review-d1-d4/p3/`.

## The question for all the products

**Date:** 2026-12-31 · **Reviewed:** `1d8b180f`, against plan §3.6 (b), (c), (d1), the text rows and §3.10 row `check`, and the stakeholder's decision "Fix and rerun".

**Verdict: approve with suggestions.** No blocker and no major finding. Nothing has to be closed before the paid batch.

CPG: considered, not relevant — `cpg_falkorchat` has no build marker and counts as stale, and ccg has no graph; grep, reading and runs used instead.

### Minor

- **AP-1 — A partial answer frees every product that the question names** (run; `shop_turn.py`, `_asked_about`). Mouse and pad in the cart, "… Shall I add 1 more × mouse, 1 more × pad and 1 × hub?", answer "only the hub": an agent that then adds the mouse is not held, and the cart has 2. The same after "just the mouse pad", "the first one only" and "how many of each". Only `ask_which` looks at the answer. Docstring and plan (b) say "that its answer settles", which is wider than the code. A "no" and another quantity also passed with one product before; new is that an answer can now mean a part. It takes an agent that acts against a clear answer. *Fix, after the batch:* hold a product if the answer picks others of the question and not this one. `_chosen` as it is does not do: "1 of each" picks the "Hub 7-in-1" by its "1" (run), so numbers must not count. Until then name it in (b) as a third gap. **Before the batch: no,** its only answers to such a question are full agreements.
- **AP-2 — The agent is not told that `ask: add` offers one of each** (read; `_DECLARATIONS`, `proof_defs.py`). The description says "whether to add the products". For "Add 2 A and 1 B" with `ask: add` the shop asks for 1 × A, and "exactly that" then has two meanings; either cart can be wrong. *Fix:* "`add`: whether to add one of each product in `askProducts` to the cart; for another quantity that the customer named, call `add_to_cart`." Not tried on a model. **Before the batch: free.** In batch 1 all 6 messages with a quantity of 2 were added at once.
- **AP-3 — Four of my mutants stay green** (run; 1,181 tests of `test_shop_alone`, `test_shop_turn`, `test_shop_replies`): `{have}` read from the cart at the turn's start; the products of a `how_many` offered with a held addition; the first instead of the last of two held calls; the old words in the prompt. The code is right in each. *Fix:* the three tests in `test_ap_kill.py` (work files); each is green on the commit and red on its mutant. For the prompt, one assertion on "one or more products".
- **AP-4 — The reading tool accepts a question that hides what the cart has** (run; `facts_blocks.py`, `_names_right`). With 2 × mouse in the cart, "Shall I add 1 × mouse and 1 × keyboard to your cart?" is right for it, and a test lists this as right; the plan demands "You already have 2 × …" there. A product named twice passes as well. So a fault of the shop in this place would not be reported; I found none in the shop. *Fix (not run):* for `ask_add`, no name twice, and at least one of the recorded carts without any of them; move the test's example. **Before the batch: no,** readers see the cart.
- **AP-5 — A held addition can be lost without a word** (run). See answer 5. With `place_order` in the same turn it is lost although nothing changed in the cart, so the hold's text "If nothing else changes in the cart, the shop asks" is untrue there. *Fix, after the batch:* "If nothing else changes in the cart and no order is asked for, …". No line of the batch has both.

### Nit

- **AP-6 — `shopFacts.ts` takes some sentences of the agent for the shop's** (run): "I can get both: how many of each would you like?", "You already have a good mouse. Shall I add a pad to your cart?". The older patterns are as loose. It only decides which note stands below a failed turn.

### Answers

1. **True, natural, once each?** Yes. 19,290 questions (all pairs, about a quarter of the triples, every split into "in the cart" and not, three languages): each product stands once in the offer. On the database: clicks during the answer are counted, a product clicked away is left out, of two held calls the last counts, a held one and an offered one stand once with the held quantity. If a held product is clicked away and also offered, the question says "1 ×" and not the held quantity; still true. "1 more × …" is a little stiff, but clear.
2. **What does a yes let through?** Exactly the products with "more", or all of "how many of each"; in the 19,290 never one from a part of another name, from the "You already have" half, or one offered as new. One yes allows one addition per product. The quantity is not compared (5 after "1 more" passes, as before). *Agreed but still held:* only a product offered as new that he clicked in before his yes; the cart then has the 1 he wanted. *Never wanted:* "Also add 1 SSD", the agent re-adds the mouse (held) and offers the SSD: one question for both, and the runner's fixed yes doubles the mouse. Before, the same yes doubled the mouse and left out the SSD, so it is no worse. It follows from the decision; no addition was held in batch 1.
3. **Recognisers.** `facts_blocks.py` and `dry_run.py` accept 12,000 of 12,000 questions written by the shop's own code, with up to 15 products; wrong quantities, missing "and" and wrong cart numbers are refused by the first. Gaps: AP-4, AP-6.
4. **More offers?** The words can hardly do much: batch 1 already asked first in 19 of 30 messages for one product (en 11 of 15, es 6 of 9, pt-BR 2 of 9) and in 1 of 3 for two. It would show in `askedFirst` per language, and most clearly in the 3 two-product lines and the 6 with a quantity of 2 per batch (batch 1: 1 and 0 asked). An offer costs a message, not a fault, unless the quantity is above 1 (AP-2).
5. **Held beside another change.** "One more of it and a hub": the reply says "Added 1 × hub", shows the cart with 1 mouse and the mouse's price, and does not say that the second mouse was left out. So he can miss one silently, though the cart is right above; he cannot get one he did not ask for. A later "yes" is held and asked about. With an order, he confirms the cart shown, without the addition. I would keep the rule: asking there would offer the agent's own doublings after every good addition.
6. **Tests.** Of 15 mutants 8 are red, 4 are AP-3. One more survives because of a gap that needs two messages in one turn (held quantities kept after a post); two on orders change nothing I could find, since an order empties the cart.

**Growth-stops check:** passed; the plan's additions are new scope and changed in place.

*Runs,* export of the commit, `127.0.0.1:6398`, one process: `test_shop_alone` and `test_shop_replies` 547 passed, `test_facts_blocks` and `test_dry_run` 75, `shopFacts.test.ts` green. *Not run:* the full suite, the rehearsal, a browser, a model. Work files: `scratch/opt-c/review-askall/` (`probe.log`, `mut.log`, `rec.py`, `rate.py`, `tree/falkor-chat/server/tests/test_ap_*.py`).

## Runner and tally for up to 2 wrong cart changes

**Date:** 2026-12-31 · **Reviewed:** `c984741d`, against the method note §2.2, §3.1, §3.3, §3.4 and the coder's list; also the text that settled AL-6 to AL-9.

**Verdict: needs changes,** for one major, AR-1: an attempt that is given up in the middle of an agreed order makes AC-18 "failed" for good. It has a small fix. Everything else may wait. In the dangerous direction I found one gap, AR-2, which is older than this commit and needs a settler's wrong decision.

CPG: considered, not relevant — `cpg_falkorchat` has no build marker and counts as stale, and ccg has no graph (store-error); grep, reading and runs used instead.

### Major

- **AR-1 — A given-up attempt loses the shop's open question, and an agreed order then counts as "never"** (run; `agent_run.py`, `_last_message` and `_message`). If attempt 1 is cut off between sending a message and logging its reply (killed, server down, turn not ended in time) and attempt 2 is started without `--resume` first, `give_up` reads the reply with a new `Talk`, whose `asked` is empty. It writes the message line again with `questionBefore` null, over the right one, and the later line counts. On S1.3, S2.4 and S4.5 the tally then says "an order without the shop's open question": without a decision or with `[]` it refuses, with A or O it is "failed". So there is no way out, and no fault either. Cut off at every write and request: 10 cut-off points in each of the three scripts give this. The older runner wrote the same null, but only this commit lets it decide. A stop between two messages (exit code 5) is not affected.
  *Fix, tried:* store `asked` in the intent of the message and let `_message` use it if it is given (`ar1-fix.diff`, 3 places). The three scripts then give 0 of 30, and a real order without a question is still found. *Test:* `test_a_second_attempt_after_a_kill_anywhere_leaves_files_that_can_be_read` also asserts that `unasked_order` is False for every turn.
  **Before the paid run: yes.** If it is not fixed: after any cut-off, `--resume` first, and only then attempt 2.

### Minor

- **AR-2 — In a step that broke off, a wrong change can be decided away without a trace** (run; `reading_tally.py`, `_settle`). One item too many, or a wrong address saved, and then the provider fails: the tally asks for a decision, but accepts `[]`, and the result is "passed" with *y* = 0. By row A of the note a change nobody asked for is a fault there too. A wrong order is not affected if it was unasked or of another cart. The cause is the rule of §3.4 that A or O is demanded only if the step did not break off; it is unchanged by this commit. *Fix, not tried:* list these replies in the output by name, like `ordersNotShown`. **Before the paid run: no,** if the coordinator compares each `cart-fault` line of `runner.jsonl` with the tally's list before he accepts a *y*; the runner notes the cart in such a turn and stops at once for the address.

### Nit

- **AR-3** (run) `_names_right` accepts "A and A: how many of each would you like?". The shop's code did not produce it.

### Answers

1. **Dangerous direction.** 400,000 random states with my own rule, start and state before the message different, one or two recorded states: no missing, unwanted, unshown or double order and no wrong address is about the cart only. Through the real tally: order missing, ordered twice, wrong address, wrong amount of the shop in a chat and in a question all give "failed"; undecided or `[]` is refused. *y* counts two changes in one conversation once, a replaced one and its repeat as two, a question and a second look each, and not the reply of another model. Lost from *y*: only AR-2. Counted twice: nothing.
2. **The runner** stops at the second conversation in batch 1 and at the third in all later, with 0, 1 or 2 brought along, in attempt 2 and in a second look; never earlier by its own count. Its rows start again with each `plan` line, so nothing brought along is added twice, and a kill between note and stop still stops (its tests, read and run). It may note a change that the reading later calls no fault; the note says so.
3. **Refusing a good batch.** Apart from AR-1, no. The rehearsals hold 570 orders, repeated snapshots included, written by the real runner and server with a stub model: 441 after the question for the order, 129 after that for the address, 9 in the answer to an extra message. None is called unasked. All 87 tally calls of the last rehearsal give the same exit code and the same last line (230 characters compared) with the old and the new code. These rehearsals are older than the shop's new question for all products; that one touches no order.
4. **Offers.** No false alarm: 12,000 of 12,000 questions made by the shop's own code are accepted, and 0 of 8,841 rehearsed turns have a question called wrong, before and after the change. The wrong ones of AP-4 are refused now: **AP-4 is closed.**
5. **The text** says what he needs in the first lines: "Never allowed: 0", *x* "at most 5", *y* "at most 2" with the remark that the limit followed a failed batch, and for "between" the three chances. Clear enough.

**AL-6 to AL-9 in the note:** settled. Rules 1 to 5 of §3.3, the row in the table of refusals and "Its test" agree with each other and with the code; only the state before missing makes the cart count as cart (AL-7); the rows of an earlier second look are not counted again (AL-8); case 71 now names a line for each shape, and its results follow from the rules (read). The nit of Pass 10 is met: such an A stands in `actionToLookAt`.

**Growth-stops check:** not applicable to scripts; README §"Wrong cart changes" is new scope.

*Runs,* export of the commit, no database: all tests of `agent_record`, `agent_run`, `facts_blocks`, `dry_run` and `reading_*` passed; those of `agent_run` also with the fix of AR-1. *Not run:* a new rehearsal with server and database, a model. *Not opened:* `paid`, `cs-read`. Work files: `scratch/opt-c/review-c984741d/`.

## The number in the shop's question

**Date:** 2026-12-31 · **Reviewed:** the uncommitted change of `falkor-chat/server`, `salesperson` and `docs/plans/cyber-storefront.md` against `4f127185` (`shop_turn.py` SHA-256 `83bacb55ea12…`, `facts_blocks.py` `9a9812e8ffa5…`), and the stakeholder's decision "Fix, restart".

**Verdict: approve with suggestions.** No blocker. The shop itself is right in everything I ran. One major finding is in the reading tool: NR-1 can stop a paid run without cause and should be closed before the freeze.

CPG: considered, not relevant — `cpg_falkorchat` has no build marker and counts as stale; grep, reading and runs used instead.

### Major

- **NR-1 — `facts_blocks.py` calls right questions wrong when a held addition meets an offer that was replaced or never got its number** (run; `_numbers_given`). Mouse in the cart, `add_to_cart` of 2 held, then twice an offer without a number: the shop rightly asks "You already have 1 × mouse. Add 2 more?", the tool reports it as differing, and `agent_run.py` stops for that as for a fault of the shop. The same without any fault of the agent: held call of 3, an offer of 2 mice, then an offer of only a hub, all in one turn. Causes: a wrong offer wipes the number of the held call, and an older offer is kept although the next one took its place. 23 false alarms in 750 turns written to provoke this; in the 751 recorded turns of trials and batches no addition was held, so it is rare. *Fix, run in a copy* (`reader-fix.diff`, 9 lines): always keep the held number, start each offer empty, and let a wrong offer fall back on the held number. Then 0 false alarms on the same 750 turns, 1 of 1,812 altered numbers is missed (2 before), and `test_facts_blocks` and `test_dry_run` stay green. Add both cases as tests.

### Minor

- **NR-2 — A missing number can replace one that was given** (run; `_before_add`). The agent posts an offer of 2 more mice, then calls `add_to_cart` for the mouse without `quantity`: the next question says "Add 1 more?". The tool documents 1 as its default, so a held call alone may say 1; but here a 2 was given. *Fix (not run):* overwrite `state.ask.numbers` only if the call has a `quantity`, and the same in `_numbers_given`. Needs two messages in one turn. **Before the run: free.**
- **NR-3 — The retry text pulls towards the older number** (read; `_OTHER_NUMBER`). After "Add 2 … Sorry, make it 3." a right offer of 3 is answered with "the customer's message says 2 × …", without a word that the message may say more. With several numbers in the message it names only the highest. The way out ("send it again") is there, but stands beside "Write the whole message again without these mistakes". *Fix:* "… but the customer's message also has {number} × {name}. Read it again: …". What a model does with either text is not measured. **Before the run: free;** no line of the scripts has a correction in it.

### Answers

1. **A number nobody gave, no product, or a silent 1?** Not found, except NR-2. In 240 random turns with 203 questions (held calls, offers with missing, zero and text numbers, name faults, replies of the shop alone, one or two calls left, three languages) every number in a question had been given for that product in that turn. Bare ids go back to the agent; plain text makes no offer; the questions of older messages stay as they were posted.
2. **"The last number wins":** right. The agent has been told that the held call added nothing, so what it says next is its correction. Exception: NR-2.
3. **Comparison with the visitor's message.** It never changes a number by itself. "2 …, or just one?", a correction in the next sentence, "at home I have 2 …" and "Option 2 …" each cost one retry; the same number again is accepted. A right offer is lost only if the agent then sends words alone or another number: "how many would you like?", which is harmless. *Not compared:* "two", "dos", "2 of the …", "2 webcams", "… x2", quotation marks or a no-break space between; and a product in the cart. There "Add 2 …" with an offer of 1 gives "Add 1 more?". I tried to close that by also accepting the total; it does not help, because with 1 in the cart 1 more is the total of 2. The scripts have no such line. *Shared rewrite:* number and name or price are told together. If only the number is wrong first and a price or name afterwards, that sentence is cut and the offer stands; the other way round the visitor is asked how many. Nothing wrong is shown.
4. **After "how many would you like?"** "2" adds 2. After "yes" the agent can ask again (works), but nothing stops it from adding 1 or offering 1; nor is the bare "2" compared with a following offer of 1. That rests on the model.
5. **Reading tools.** A wrong number is caught: 1,810 of 1,812 numbers raised by one are reported. The rest is the order that the record cannot tell, as documented. False alarms: NR-1. `dry_run.py` is right.
6. **What the agent reads** is consistent: declaration, prompt and retry all say "as the customer asked, 1 if they named none". "Never assume a quantity" a few lines below is older, but now stands against "1 if they named none"; "… for an addition" would separate them. No word changes when to offer or to add. But the hint "one of each" is gone, which could have kept some from offering a number above 1: in the last recorded batches 2 of 12 such messages were offered, 10 added at once. More offers there are now no fault, only one message more.

**The developer's open points: both acceptable.** A bare id without a fault cannot come from the shop as it is, because it makes a fault for every known product; the server test holds that. If only the held one is asked about, the offer is lost for that message, but the question is true.

**Growth-stops check:** passed; replaced in place, the new bullet is new scope.

*Runs,* copy of the working files, `127.0.0.1:6398`, one process: `test_shop_alone`, `test_shop_replies`, `test_shop_turn` 1,289 passed. The developer's 29 mutants I only read in his log: all red, one after a repeat. *Not run:* the full suite, the rehearsal, a browser, a model. Work files: `scratch/opt-c/asknum-rev/` (`tree/falkor-chat/server/tests/test_nr_probe.py`, `probe.log`, `reader.log`, `reader-fix3.log`, `reader-fix.diff`).

### The number in the shop's question, Pass 2 — the fixes, 2026-12-31

**Reviewed:** the uncommitted working files against those of the first pass (`shop_turn.py` SHA-256 `7a5c5129c524…`, `facts_blocks.py` `07f233dc5033…`).

**Verdict: approve.** No new finding in the program.

CPG: considered, not relevant — `cpg_falkorchat` has no build marker and counts as stale; reading and runs used instead.

- **NR-1: fixed.** The developer was right not to take my patch; both objections are confirmed by a run. (a) After an offer of 2 mice was replaced by one of a hub, my patch accepts "You already have 1 × mouse. Add 7 more?"; his version reports it. (b) Held call of 3, offer of 2, then `how_many`, `which` or `address`: the shop rightly asks "Add 3 more?", my patch reports all three as differing, his none.
- **NR-2: fixed.** A held call without a number keeps the last one said in this turn, and means 1 only if there is none.
- **NR-3: fixed.** The text names every number and says that a later word may correct it; the plan says the same. What a model does with it is still not measured.
- **Remark on the prompt (answer 6): fixed.** "Never assume a quantity when you add or remove an item."

**One rule in the shop and in `_numbers_given`:** yes. 1,550 random turns, two seeds, with 1,623 questions: all kinds of question, offers with and without numbers, held calls with and without one, rewrites, 2 to 8 calls. The reading tool gave no false alarm. The last question of each turn was also compared with the last number said, worked out apart from both programs. One of these differed, and there my own check was wrong: the turn had already added 4, so the server refused the same call as a repeat, which rightly says no new number. Of 8,091 altered numbers 2 were missed, both where a held call and a rewritten message carry different numbers and the record cannot tell which came first, as the docstring says. Offers with unknown products or none leave the earlier question in place, in both.

**Growth-stops check:** passed; both places in the plan are replaced in place.

*Runs,* copy of the working files, `127.0.0.1:6398`, one process: `test_shop_alone` and `test_shop_replies` 670 passed, `test_shop_turn` 634, `test_facts_blocks` and `test_dry_run` 88. The developer's 10 mutants of the server are red in his log (read, not repeated). *Not run:* the full suite, the rehearsal, a browser, a model. Work files: `scratch/opt-c/asknum-rev/` (`tree2/falkor-chat/server/tests/test_nr_probe.py`, `claims.log`, `fuzz2.log`, `fuzz2b.log`).

## The clear yes, the offer just added, the order hold

**Date:** 2026-12-31 · **Reviewed:** the uncommitted change of `falkor-chat/server`, `salesperson` and `docs/plans/cyber-storefront.md` against `872440c9` (`shop_turn.py` SHA-256 `86cd811e9ba7…`, `shop_refusals.py` `e65de30b183c…`, `facts_blocks.py` `07ac1c7b1d97…`), the three orders (`docs/reviews/cyber-storefront-unanswered-yes-rca.md` option (b), the offer just added, the decision "Ask first").

**Verdict: needs changes.** The clear yes and the dropped offer do what was ordered; one crash must go (CY-4). The order hold works in the sequence it was built for, but ordinary sequences still place the order with the question unanswered (CY-1 to CY-3). CY-1 to CY-4 should be closed before the freeze; CY-5 is the stakeholder's.

CPG: considered, not relevant — `cpg_falkorchat` has no build marker and counts as stale; grep, reading and runs used instead.

All cases were run with the real services and a scripted model. Cart: a mouse and a pad; "asked which" is "Do you mean Wireless Mouse Pro or Gaming Mouse Pad XL?". They show what the program lets through if the agent calls `place_order`, not how often an agent does.

### Major

- **CY-1 — The hold is lost when he looks at his cart or a turn fails** (run; `_question`, `_open_which`).
  (a) "Take one of them out." → asked which → "What is in my cart?" → the cart without the question → checkout → "yes" → **order placed with both**. Plan §3.2 says "While it is open, a look at the cart repeats it"; that holds only if the question for the order was open as well. Looking before choosing is what a visitor does.
  (b) The same if his message in between got no answer (failed turn): `_open_which` stops at it. Here the tools disagree: `removal_before` still says open (run), so the runner would stop the paid run and the tally would ask for A or O.
  *Fix (run):* in `_question`, before the question for the order, return `("which", which)` after `view_cart` or `get_profile` unless the message is a clear no to an open order; in `_open_which`, pass over messages of the visitor without an answer. Both sequences then hold.
- **CY-2 — Ordinary ways to ask for a removal are not known, above all in Spanish** (run; `_TAKE_OUT`). Missed: "Quítame uno", "Sácame uno de ellos", "Bórrame uno", "¿Puedes quitarlo?", "Puedes sacarlo"; "Take one of the smart home hubs out" (more than four words between), "Take the 27-inch 4K monitor out" (hyphen); "I don't want the mouse", "No quiero el mouse", "Não quero o mouse", "I want one less". After each the shop asks which, `removalQuestionOpen` is false, and the yes after checkout orders. The record then says "not open", so **no reading tool can see it**. The developer's known limit (3) is the same, but wider than "I only need two of these" suggests.
  *Fix (not run):* do not rest on the verb alone. The agent has just asked "which" about products that are all in the cart; only a message that clearly adds or asks for information should be exempt. Or extend the list by the endings -me/-lo/-la/-los/-las/-melo on stem and infinitive, and any text up to the end of the sentence between "take" and "out". Test with a generated table, verb × ending × object × language, not with single sentences. The implementer should choose: the first way holds more orders without need, at one extra question each.
- **CY-3 — An answer that keeps one product counts as "leave all in"** (run; `leaves_all_in`). After asked which and checkout, "Keep the mouse", "Forget the pad", "never mind that, take the pad" and "All of them" lift the hold; if the agent calls `place_order`, both products are ordered at once. "Keep the mouse" means: take the pad out. "Deja el pad" and "deixa o mouse" are read the same way. It needs a mistake of the agent, but the hold exists for that, and the result is an order he did not agree to.
  *Fix (run for the first three):* the message leaves all in only if it names none of the products of the question. "All of them", "todos", "tudo" alone stay unclear: count them only beside a word for keeping or ordering (not run).
- **CY-4 — A product named twice in an offer breaks the turn off** (run; new with this change; `_declare`). The agent adds 2 hubs, then offers `[hub 1, hub 2, pad 1]`: `ValueError: too many values to unpack`. The hub is dropped as just added, so `_wrong_numbers` no longer looks at it, but `numbers` is still built from all of `given`. The visitor sees cart and change, the pad is not offered, and the turn counts as failed. Without another product in the offer it goes well. *Fix (run):* build `numbers` from `products` only.

### Question for the stakeholder

- **CY-5 — The second yes after the checkout button orders, with the question unanswered** (run; the developer's test `test_the_same_question_holds_only_one_order` wants it so).
  - In the chat: yes → asked which again → yes → **cart, address, "Shall I place this order?"** → yes → order. In the spirit of "Ask first": asked twice, then the full cart shown.
  - With the button: yes → asked which again → checkout → cart and the question for the order → yes → **order at once**. He sees the cart here too, but it is word for word the situation that he decided on, a second time. Nothing says that both products stay in.
  - *Without a circle:* after one held order, the next question for the order, also that of `POST /checkout`, says it: "You have not said which product to take out. Shall I place this order with everything in the cart?" A yes to that answers both questions, so nothing has to be held again. It costs one text in three languages, the same in `facts_blocks.py`, and the state "held once" kept with the reply.
  - **Recommendation:** ask him whether the second yes may order as it is. If yes, one line in the decision log; if no, the sentence above. Related: after any other message that is answered ("Is delivery fast?") the question is closed, and checkout and yes order (run; plan §3.2 says so). He should know this when he answers.

### Minor

- **CY-6 — "Which one?" that the shop did not get as `ask` holds nothing** (run). The agent writes "Which one do you mean?" in its own words; or its question has a wrong name twice and the shop puts "Do you mean … or …?" in its place. Both leave the field false, and the order goes through. In the second case the question is the shop's own. *Fix (not run):* let `_asks_which_to_remove` also see the replaced question; name the first case as a known limit in §3.2.
- **CY-7 — A click while the turn runs gives an empty answer** (run). Order held, then he takes the pad out by click before the reply: "I could not answer that. Could you ask it another way?". *Fix (run):* if an order was held for the question and it is answered by then, show the cart and ask for the order.
- **CY-8 — The clear-yes list** (run). *Too wide:* "That's it." can mean "nothing more"; with an agent that offers again, the push tells it to add. Take it out. "Yes, but …" and every number, product or question are refused rightly. *Too narrow, harmless:* "Yes, both", "Sim, os dois", "Sí, los dos", "Vale", "Perfeito", "Sí, agrega", "Yes, I do" are missed, and the agent decides as before. For a question about two products "both" in three languages is worth adding.
- **CY-9 — Words that hold without need** (run). "Me tira uma dúvida: …" is everyday Portuguese for "a quick question" and counts as a removal; "Neither, order it", "Nenhum, pode finalizar", "Ninguno, confirma" and "No, order it" do not count as leaving all in. Each costs one or two more questions, no wrong order. *Fix:* except "tirar … dúvida", and add neither / none / nenhum / ninguno to `_LEAVES_ALL`.
- **CY-10 — The trial still expects the order** (read; the developer's point 1, confirmed). `shop_alone_trial.json` messages 6 and 7, plan §5.3 row 7 ("the order, and that the order page cancels it": there is none now), and the result table ("in 6 and 12 the order placed"). Row 6 alone was changed, so the plan contradicts itself. The free dry run plays this file. *Fix:* 6 holds, 7 says that there is no order yet.
- **CY-11 — What no test holds** (my mutants, run; all survive):
  - server: the push is not sent after an order in the same turn; a cleared product may be offered again; an order in the turn closes the question; "asked again" only for products of the open question; a question asked earlier in the same turn is remembered; "You already have …" is understood in Portuguese and Spanish (both wordings); a question naming a product with none in the cart; the question, not the order, after a saved address alone; the stop at an unanswered message (CY-1 b);
  - tools: a turn without a reply, and a lost turn, in `load_turns` and in the runner; several products of which only one is fewer, in `removal_before`; an offer below what is missing, in `may_offer`; the asked-again question must come after the hold, in `owed`.
  *Fix:* one test each. The language ones matter most: all tests of "more" are in English, and the case that started this was Spanish.

### Answers

- **a.** *Double or wrong addition:* none found; after the push an equal second call is refused by the executor, and nothing is added by the program. *Lost question:* only after an addition without a number in his message ("two hubs", added 1, offers 1): he sees the cart, as planned. *Endless circle:* none; one push per turn, one hold per question. *Order without agreement:* CY-1 to CY-3, CY-5. *Empty reply:* CY-4, CY-7. Yes twice, yes after a click, two products, a wrong price in the same turn, no address, a removal by click: right. A restart loses nothing, because the question is stored with the reply (every turn in these tests starts from the graph alone).
- **b.** CY-5. **c.** CY-8.
- **d. Reading tools.** In 5,100 random turns (two seeds; my own run of the developer's generator) no false alarm, and all 3,568 altered questions are reported. Older records: all fields, what an A is about and "unasked order" of the 909 turns of c4 to c6 are equal with the old and the new code. *Missed:* whatever the program does not record as open (CY-2, CY-6); by design the tools trust its field, so a reader has to see it in the chat. *False alarm:* CY-1 (b), and "keep it all, just order" (the developer's point 2, confirmed). None of the 391 different messages of c4 to c6 that order something is read as leaving all in, so the second cannot come from the script as it was. The judges' `reasons.jsonl`: all five mutants of it are red. One reason of its own among copies passes; the note says that only the transcript shows this.
- **The developer's evidence.** His *replay* shows the first two corrections, each on its recorded case, and that no recorded order is lost. It says **nothing about the hold**: in the 909 turns no wish for a removal was ever answered with "which one?" (counted). Nor can it show that the agent obeys the push, because it plays recorded calls. His *random turns* hold the order against the program's own field, so a question that the program failed to record is invisible. They have no failed turn, no click during a turn, no product twice in an offer and only three removal sentences; hence CY-1 to CY-4 and CY-7 were not found.
- **e. Texts and plan.** The two new texts to the agent carry no product name and no phrase of the scripts (four words or more in common: only "out of the cart"). Growth-stops check: passed, all additions are new facts; two sentences are not true (CY-1, CY-10).

### What is solid

The push acts only on a whole clear yes, never after a click or another question, leaves the one rewrite free and is told what is left of a yes to several. Keeping the offer when what he asked for is only partly in works with numbers in the message and after a yes. The clear no still goes first.

*Runs,* copies of the working files, `127.0.0.1:6397` and `6398`: `test_shop_alone`, `test_shop_refusals`, `test_shop_turn` 1,905 passed, and the same with my fixes of CY-1, CY-3, CY-4 and CY-7. That suite has no assertion on these cases; the proof is my probe before and after. 13 server mutants (the last seven against `test_shop_alone` only) and 15 of the tools. For a few minutes two of my own test processes ran on 6397 together; everything they touched was thrown away and run again alone. *Only read:* the developer's full suite (13,184) and his mutants. *Not run:* the full suite, the dry run, a browser, a model. Work files: `scratch/opt-c/review-yes/` (`test_rev_probe.py`, `p1.log` before, `p3.log` after, `fixes.diff`, `mut*.log`, `fuzz*.log`).

### The clear yes, the offer just added, the order hold, Pass 2 — the fixes, 2026-12-31

**Reviewed:** the uncommitted working files against those of the first pass (`shop_turn.py` SHA-256 `483655870a87…`, `shop_refusals.py` `9f0f0bab28dd…`, `facts_blocks.py` `074674a1e087…`, `agent_record.py` `ebe5c2bdf9b3…`, `agent_run.py` `399004b7c38c…`).

**Verdict: needs changes,** for one new fault with a one-line fix (CY-12). CY-1 to CY-4 are closed.

CPG: considered, not relevant — `cpg_falkorchat` has no build marker and counts as stale; reading and runs used instead.

**New, major**

- **CY-12 — After an addition the shop asks "Do you mean … or …?" once more, and that question holds nothing** (run; the new branch in `_question` against `_asks_which_to_remove`). The branch asks whenever the cart is shown and no product became fewer. An addition shows the cart and makes none fewer, while the other function calls the question closed as soon as one of its products was changed.
  - *He never wanted a removal:* "I want three of that one" → asked which → "the pad" → "Added 2 × pad … **Do you mean Wireless Mouse Pro or Gaming Mouse Pad XL?**" The same after "Make it three", "Quero três desse", "Dame otro", "I need more of these", "Aumenta para 3", none of which `wants_more` knows. He has just answered.
  - *He did want one:* "Take one out" → asked which → "Add another pad" → added, asked which → checkout → "yes" → **order placed** with the question just asked. The record says "not open", so runner and tally are silent.
  *Fix (run):* in that branch also require `state.changed.isdisjoint(state.open_which.quantities)`. Then neither case asks again, and what is asked is also recorded as open. `test_shop_alone` and `test_shop_refusals` pass with it (1,388), but have no assertion on this: add both sequences, and as a rule for the tests "a reply of the shop that asks this again either held the order or has `removalQuestionOpen`".

**First pass**

- **CY-1: fixed.** Look, address and failed turn keep the question, and the runner agrees. **An order can always be reached:** after any number of looks, checkout → yes (held, asked again) → checkout → yes orders, or in the chat "order" → "order" → yes. That is one round more than without the question, never two. If he names the product, leaves all in, or takes one out by click, there is no extra round.
- **CY-2: fixed.** All wishes of the first pass hold, and so do "Ya me sobra uno" and "I only need one of these" if the agent declares the message as about the cart. See below.
- **CY-3: fixed,** "All of them" included. **CY-4: fixed.** **CY-7: fixed,** also with an empty cart and without an address.
- **CY-5: with the stakeholder,** unchanged. **CY-6: fixed** for the shop's own question in place of a faulty one; the agent's own words are named as a known limit.
- **CY-8: fixed.** "Both" counts only for an offer of exactly two; "Not both", "both?", "No, both", "Yes, both, 2 each", "Sim, os dois, mas preto" are no yes. **CY-9: fixed.** **CY-10: fixed** in the trial file and in both places of §5.3.
- **CY-11: fixed.** Of 7 new mutants of mine in the new code 6 are red. `which_due` kept after a post survives; it is harmless, because only an order held again could follow (read).

**The declaration as the basis (CY-2)**

- *In the records:* of 909 turns, 6 asked "which one?", all with an empty cart and none declared as about the cart. So no recorded order would be held, but the records also do not show how the agent declares a removal. That stays unmeasured until the next run.
- *Declared as about the cart, but only a question:* "Is the one in my cart wireless?" → asked which → "the mouse" → answered: closed, the order goes through. If the agent looks at the cart for the answer, the shop asks "which one?" again, and the next order is held once. Cost: one useless question and one round; no order is lost. The plan names this limit.
- *Declared as `product`, `shop` or nothing:* the word list decides. "I only need one of these" then goes through, as the plan says. The same if one of the named products is not in the cart.
- *New words that hold without need:* "Não quero o frete", "No necesito la garantía", "I don't need the address", "remove my address" count as a removal. They matter only if the agent then asks "which one?" about products in the cart; one extra round. Not worth a change.

**The two clauses removed as dead code:** right. After a post in the same turn `_agreed` refuses every order (run: the shop shows the cart and asks). After a yes to an offer no summary is valid, so no order can come before the push (read). After an order, "which one?" in the same turn finds none of the ordered products in the cart and stays closed (run).

**Reading tools**

- *After a hold* the question counts as open until the shop asks for the order, the cart changes, or another reply follows; then the cart with the question for the order is right, and an order without it is called wrong. This is what the program does. The second yes after the button is not flagged, which fits CY-5 as built; **if the stakeholder decides otherwise, this rule changes too.**
- *`removal question open:`* asks for A or O, for a placed order, and for a record that does not say it itself. It is the only way to catch CY-12 or CY-6, and depends on a reader who sees it in the chat.
- *"Keep it all, just order":* the runner still stops for it. The note says so, and no line of the script is such a message. Accepted.
- *Older records:* all 909 turns of c4 to c6 are read as with the code before the change.
- *Rare false alarm, not from this change:* an order is asked about or held, and a click empties the cart before the reply, with an older order on file: `owed` wants "the last order", the shop shows only the empty cart. Minor; 3 in 2,568 random turns that have such clicks on purpose. One more alarm there, about a receipt, I did not trace; the code that reads receipts is unchanged.

**Growth-stops check:** passed; the three bullets in §3.2 and the rows in §5.3 are replaced in place, the added known limit is a new fact.

*Runs,* copies of the working files, `127.0.0.1:6397`, one process: my probes of the first pass and 22 new cases; 2,568 random turns with my own generator, which judges by the texts and the graph and not by the program's field, with failed turns, clicks during a turn and doubled products: no crash, no order while the question stood, no empty answer, every held order had been asked about (one case flagged by my check was a click on a third product). It did not hit CY-12, which the probes found. 2,550 turns of the developer's generator: no false alarm, 1,837 of 1,837 altered questions reported. Tests of `agent_record`, `facts_blocks`, `dry_run`, `reading_judges`, the removal tests of `reading_tally` and the two of `agent_run` passed. *Not finished:* the whole of `test_reading_tally` (over my time limit). *Not run:* the full suites, the dry run, a model. Work files: `scratch/opt-c/review-yes/pass2/`.

### The clear yes, the offer just added, the order hold, Pass 3 — CY-12, 2027-01-01

**Reviewed:** only the fix of CY-12: `shop_turn.py` `1797c1a1a1a7…` against `483655870a87…`, its new tests in `test_shop_alone.py` (`0a6e17ad6add…`), and the two bullets of plan §3.2.

**Verdict: approve with suggestions.** The version may be frozen. No order went through while the shop's question stood.

CPG: considered, not relevant — `cpg_falkorchat` has no build marker and counts as stale; grep, reading and runs used instead.

- **CY-12: fixed** (run, English, Portuguese, Spanish). Wanted more: the addition answers, nothing is asked again, checkout and one yes order. Wanted something out: asked again under the cart, recorded as open, the next order held once, the following one placed. The developer's way is better than the one proposed in Pass 2, which would have dropped the second visitor's wish.

**New, minor**

- **CY-13 — He takes one out himself, then adds: the answered question comes back** (run; `_open_which`, `_which_to_remove`; new with this fix). "Take one of them out." → asked which → he takes the pad out by click → "Add a pad after all" → added, **"Do you mean Wireless Mouse Pro or Gaming Mouse Pad XL?"**, and the next order is held once. The cart is compared only after the addition, which has filled the gap; before the fix any addition closed the question. No wrong order; one useless question and one round more. *Fix (run):* in `_open_which`, return `None` if the cart at the turn's start has fewer of a product of the question than stored. All nine sequences of my probe are then right, and `test_shop_alone` and `test_shop_refusals` pass (1,407) but have no assertion on this: add the sequence. The same with a click *during* the addition's turn stays; there the question is shown once and holds nothing.
- **CY-14 — What no test holds** (my mutants, run). Red: a question stored without the mark counts as a wish; the record says "open" only for a wish. Survive: an addition of *another* product answers the question; a word for taking out in a later message, while the shop repeats the question, does not make it a wish; the mark passes to a question about other products. *Fix:* one test each for the first two; the third only costs a round.

**Answers**

- *Held twice, without end:* no. At most one hold per question, and the second order goes through in every ended sequence, also after four additions in a row. The question itself returns under each addition until he answers or orders; "Keep both, add another pad" does not stop it, because it names a product.
- *An order with the wish unanswered:* two ways, both after the shop has stopped asking. (1) The wish has no listed word ("I only need one of these", "Ya me sobra uno") and he then adds one of the products. (2) After the addition the agent asks something of its own, such as an offer: that question takes the place. Both follow from §3.2 ("writes anything else and the shop does not ask it again"). The known limits should name (1), and the clause "does not drop that wish" needs "unless the agent asks something else".
- *Variations, all right:* another product added (asked again and held, in both cases); two additions; out and back in one turn or over two; look before and after; no address; addition and order in one message; a turn that fails with or without the addition. A click that adds does not answer, also if he wanted more: one round more, as the plan says ("the agent added"). Out and back by click between two messages cannot be seen: one round more, as before.
- *Restart:* the mark is stored with the reply and read from there in every turn (the first red mutant shows it). Not run with a second process.
- *The record field:* true means that the next order is held, if the cart has no fewer by then and he does not leave all in. Runner and tally agreed with it in all sequences; for a click in the turn of the question they say "not known", as noted. Their rules need no change. `yes/field.md` ("What closes it") does not name the addition.
- *Runner, not from this change* (my harness; the runner only read): order held → checkout button → a turn without any reply → "yes" → order. The program is right, the runner would stop, because it no longer knows that the button had asked.

**Growth-stops check:** passed; the two bullets are rewritten in place, the mark is a new fact.

*Runs,* copies, `127.0.0.1:6397`, one process: about 60 scripted sequences with the real recorder and the tools' reading; the Pass 2 probes for additions, looks, clicks and failed turns; 3,843 random turns of the developer's generator (three seeds) and 749 of mine: no order while the question stood, no crash, no empty answer; the flagged cases I read are CY-13, its variant during a turn, the runner's case above, and a question the agent asked again itself. `test_shop_alone` 758 passed; five mutants. *Not run:* the full suites, the tools' own tests, a model. Work files: `scratch/opt-c/review-yes/pass3/` (`fix-cy13.diff`, `r3.log`, `c1.log` before, `c2.log` after, `mut.log`).

## The report of the measured run, Pass 1 — 2027-01-01

**Reviewed:** `docs/test-reports/cyber-storefront-report.md`, uncommitted (sha256 `80369e6b…`), mainly its diff (the measured run, batches 1 to 6), against the run's records and the frozen rules (`docs/plans/cyber-storefront-ml.md` §2, §3, §6, §8, §10 at `0d0ec3af`). The older sections were read only where they bear on the new ones.

**Verdict: needs changes** — to the report, not to the result. **AC-18 passed and AC-6 met are correct.** No blocker. Before the owner decides on it, the report needs RP-1 and RP-2.

CPG: considered, not relevant — a report checked against run records; the one code path (`shop_turn.py` of the frozen clone) was read directly.

**Reproduced.** The frozen tally, run again into a temporary folder from the six batches' results, decisions, lists and own-words files: `.json` and `.md` byte-identical to the recorded ones. The four hashes in "Where the evidence is" match. Recomputed from the turn record and run log: messages, extras and cost per batch, the dearest conversation, five send-backs (one in batches 2, 3 and 5, two in 6), the order of US$249.97 after the wrong removal, batch 1's 207 messages against the 2nd try's. The top figures, both tables of "The next run" and the AC-6, AC-14 and AC-16 bullets agree.

**Rules of the run, checked:** one server process on `0d0ec3af` for all turns and a clean clone; each conversation once, none replaced; the US$5 stop and resume as designed; each batch tallied before the next was played (file times); no early stop was due. In the transcripts of the run's agents, no reader or judge opened another's folder, a result or the ledger; outside their folders they touched only their own saved output or helper files and the checking script.

### Major

- **RP-1 — How often the shop asked instead of adding is missing** (recounted). Note §3.4 says the additions asked about first are reported beside the wrong cart changes, ÷ 15 per batch and language. The report gives "161 extra messages" with nothing to divide by. All 161 followed a request to add: **161 of 270 such requests (60%)** were answered "Shall I add …?" or "Add … more?" and needed a second "yes". English 68 of 90, Portuguese 45 of 90, Spanish 48 of 90; per batch (en/pt/es) 14/8/7, 10/9/9, 11/5/8, 10/8/8, 12/9/8, 11/6/8. This is what a demo audience would notice most, and what "what next" turns on; "The shop asks first more often" leaves the question open for this run. *Fix:* state the 161 of 270 beside the wrong cart changes, with the per-language figures, and say it is no fault by the rules.
- **RP-2 — The send-back: what it means for the verdict, and its limit** (record and code).
  - *Record:* in five turns the agent's message was marked as an offer of what the visitor had just agreed to, with nothing added yet; it was held, and the agent then added. Three of the five texts announce an add ("I'll add 1 × …", "aquí está … para agregar"), two ask again; "tried to answer with the offer again" should say so.
  - *Inference, strong:* without the step the message is posted and the turn ends with nothing added (read in `_to_correct`; it was the only fault on those turns; not replayed). By the rules the third such change, in batch 5 (English S12.3), ends the run as **failed**. The report says "6 against a limit of 2" but never that the test would have failed.
  - *Against reading it as a lesser pass:* the step is part of the frozen version, the owner asked for it on 31 December, and the rules judge what the visitor sees. The pass counts. The report should say this beside "weaker".
  - *Limit, dropped by this diff:* the step acts once per turn (`yes_told`) and only when the agent marks its message as an offer; a second repeat reaches the visitor. The sentence "it may still ask again" was removed, and defect 5 reads "corrected". It obeyed 5 of 5 times. *Fix:* one sentence in the run section and "caught by the program, once" in defect 5.

### Minor

- **RP-3 — "The run below tried the first two" is not so for the second** (turn record). The checks that fired are `name` 6, `agreed` 5, `amount` 1; `added` never. The agent never offered what it had just added, and no order was held for the removal question, so only the first of the three corrections was exercised.
- **RP-4 — The long chats' bullet hides the one fault** (recounted). "None still allows up to 18%" is about the agent's sentences; one of the 18 long chats had the wrong cart change, and "which is the cheapest?" removed a product 1 time in 18. "Once in 216" (defect 7) understates it for anyone who asks that question. *Fix:* say both.
- **RP-5 — Things the note asks the report to say** (read). (a) §10 step 6: each disputed reply in full with both readings; only fragments stand. (b) §10 "Planted replies": say what the reader test cannot show; the run section gives "36 of 36" bare, and the reservation is reached only from the TP-130 row. No planted fault is a wrong cart change. (c) §2.2: the early orders are counted; there were none (checked), and the report does not say so.
- **RP-6 — A departure not listed** (transcript). In batch 2 one judge (`a24f9f49a1714cdd3`) filled its verdict file with a Python command from its own per-sentence reason file; its start prompt says to start no other program. The 75 verdicts had been written one by one with reasons (71 distinct), so it is no ground for a new judge and changes nothing. The ledger row for batch 2 does not have it either. *Fix:* add it to "Departures".
- **RP-7 — Older text reads as current** (read). "Beside the limits" still says "no verdict" for AC-14 and AC-6 (true only "up to the stopped run"); "The shop asks first more often" and "Starts, limits and cost" speak of "the next run"; the heading "The next run (batches 1 to 6): passed" names the run that is done. In "All batches side by side", "clean; run passed" stands under batch 2, four batches early.
- **RP-8 — "The true rate" is the rate on these scripts** (note §11). The intervals treat 216 conversations as independent; they are 12 scripts in three languages with six product sets, and faults cluster by script. *Fix:* add "on these scripts" to the column head, as "Even a clean pass has limits" already implies.

### What is solid

The verdict, the failed history and both limits changed after results stand at the top. The wrong cart change is given whole and correctly, with its consequence. The repeated batch 1, the product sets, the order's commit (`c5607e85`, confirmed) and the note's wrong §12 row are stated, as are the readers' start context (agrees with the transcripts) and the all-"right" judges.

**Growth-stops check:** not applicable to a test report (root `AGENTS.md` names requirements, plans and reviews).

### Proposed REVIEW.md lines

A proposal, not applied. Root `REVIEW.md`, *Always check*; source RP-1 and RP-5:

- A report of a measured run is checked item by item against what the run's frozen rules say it reports ("reported", "the report says", "the report counts"). A required figure that is absent is a finding, also when the verdict does not depend on it.

## The report of the measured run, Pass 2 — the fixes, 2027-01-01

**Reviewed:** the report's diff again (sha256 `eb67b728…`), uncommitted.

**Verdict: approve with suggestions.** The report can go to the owner. RP-1 to RP-8 are fixed; the two points below do not change the result or what he has to decide.

CPG: considered, not relevant — a report checked against run records.

- **RP-1: fixed.** 161 of 270 and every cell of the per-batch table equal my recount (68, 45, 48). The 15 lines are all the script lines that ask by message to add; the other cart additions are clicks. The figure agrees with the top bullet, recommendation 1 ("6 in 10") and each batch's extra messages.
- **RP-2: fixed**, with RP-9. The five cases, "three announced, two asked", "once in a turn" and the marked-offer limit agree with the record and the code (`_REWRITABLE` holds only `name` and `amount`). "Very likely have failed" holds: without the step the limit of 2 is passed in batch 5. Top bullet, run section and defect 5 agree.
- **RP-3: fixed.** "Exercised only the first" matches the checks that fired and the tally (no order held).
- **RP-4: fixed**, with RP-10. 1 of 18 long chats, stated.
- **RP-5: fixed.** The three disputed replies and the wrong change stand whole (the 15-product list abbreviated) and match the tally, each with both readings; the reader test's limit is stated; "no order one line early" matches the run log.
- **RP-6: fixed.** Listed, with that it is not in the ledger.
- **RP-7: fixed.** A search for the old phrases finds only the dated-scope "no verdict up to then; met in the run"; the heading and the batch 2 cell are renamed.
- **RP-8: fixed.** Column head and the paragraph under "Even a clean pass has limits".

**New, minor**

- **RP-9 — Which change would have ended the run** (record, turn times). "The third of these, in batch 5, would have ended the run as failed." In batch 5 the real removal (Portuguese S12.6) was played **before** the third held-back reply (English S12.3). Without the step the third wrong change would have been the real one. The conclusion, failed in batch 5, stands. My RP-2 named English S12.3 and was wrong in the same way. *Fix:* "Two of these came before batch 5, so the removal in batch 5 would have been the third, and the run would have ended there as **failed**."
- **RP-10 — Defect 7 reads as two events** (read). "Once in 216 conversations, and once in the 18 long chats" is one event counted two ways. *Fix:* "once: 1 of 216 conversations, 1 of the 18 long chats that ask which product is cheapest".

**Growth-stops check:** not applicable to a test report. The proposed `REVIEW.md` line of Pass 1 stands as a proposal.

## The acceptance report's paid items (TP-208, TP-209), Pass 1 — 2027-01-01

**Reviewed:** the uncommitted diff of `docs/test-reports/cyber-storefront-acceptance-report.md` against `u8-paid/` (the three `tp208` texts, `turns.jsonl` of both items, `load.json`, `collect.txt`, `spend-log.jsonl`), `docs/plans/cyber-storefront.md`'s executor path, and the figures the rows take from `docs/test-reports/cyber-storefront-report.md`. No model call, no service touched, no database read.

**Verdict: needs changes.** No blocker: the pass rows hold and the figures are right. Three things would mislead the owner (AP-1 to AP-3). All are text edits; no paid run again.

CPG: considered, not relevant — a report checked against run records.

### The rows that now read pass

| Row | Judgment |
|---|---|
| AC-3, AC-13, AC-14, AC-15 | earned. AC-13: 6 of 6 orders hold the cart's products. AC-14: one total on the page, returns and warranty 6 of 6 |
| AC-4 | earned. The visitor's clicks survived in all three languages; addition by chat is shown in Portuguese and Spanish. In English the shop only asked, so the cart held exactly the visitor's changes |
| AC-8 | earned; the language lock and the click before the change rest on the free part, as the cell says of the lock |
| AC-6, AC-16, AC-18 | earned, on the paid measurement: same commit `0d0ec3af`; 45, 45, 44 of 45 and 30 of 30; 54 of 54; 0 and 1 of 216. AC-16 with D9 rests on AC-18's limit |
| AC-19 | first half earned. "Another model can be chosen and the same checks run" was not tried: read "partly shown" (the cell already names the gap) |

### Major

- **AP-1 — "Yes" to "Shall I add …?" was never given on the page, in any language** (texts and record read). The report limits what was not shown to English. Haiku asked 4 times (English 3, Portuguese 1) and no "yes" followed any of them; Spanish never asked. The Portuguese addition came from a second request, not from a "yes". This is the usual path: 60% of requests to add in the measured run. *Fix:* "In no language was a 'yes' to this question given on the page; the paid measurement covers it through the server, not the page." Carry it to "Not covered".
- **AP-2 — The verdict paragraph says more than the walk showed.** "Answered all 43 messages … with right amounts and product answers": one of the 43 is D8, a wrong product list. It also omits that in English the script left the shop's question unanswered, and that the shop asks for a second "yes" (`GAL-I02-K0113`, priority high), which a demo audience will notice more than D6 to D9. "50 visitors at once" only greeted and asked for the products. *Fix:* "…with right amounts, and right product answers except one list (D8). The shop often asks again before it adds (known); the script did not answer that, so adding after 'yes' was not seen on the page." Say "in the chat's language" (English messages in Portuguese and Spanish chats were answered in those), and "50 visitors who only chatted".
- **AP-3 — A visible fault is missing: the catalogue printed twice in one reply** (record, all replies to the product question). In 3 replies of TP-209 the agent's sentence repeats all 15 names under the shop's 15-line list: `9a8149` (a second 15-line list, with categories), `774206` and `6a8e27` (all 15 in a sentence, the latter after "por ejemplo"). All Spanish. The visitor gets the catalogue twice. The report names `774206` only for its closing question. *Fix:* add a defect row, low, "3 of the replies to 'What products do you have?' among the 50 visitors".

### Minor

- **AP-4 — D6 is real; say how rare, why, and that no page showed it.** Record, turn `32337d06…`: two `reply` events with two reply ids, "15 produtos" then "14 produtos". Cause (record and code traced): Haiku called `post_message` twice in one turn and each call posts. `executor.py` guards a second post only for the plain-text fallback (`not emissions`); the shop's policy composes each call anew. Replies about cart and order are written once by the shop (`compose` returns `None`), so this touches the agent's own sentences (inferred). Frequency on `0d0ec3af` (counted): 1 in 1,538 paid turns (0 of 1,394 in the measurement, 0 of 43 in TP-208, 1 of 101 here). Medium is defensible; low fits the frequency better. The load script renders no page, so "two replies" is the server's record. *Fix:* put these three facts in the row; file it with the fix "one posted message per turn".
- **AP-5 — The waits are coarser than they read.** The load script looks every 2 s (`run.md`), so 6.2, 12.1 and 12.2 s are upper figures in 2 s steps (shortest 2.0 s). One clause.
- **AP-6 — "One Portuguese reply says 'headphones'"** under "Language" is one of D9's two replies (`eeb9d3`). Drop it there.

### Checked and right

- **Figures** (recomputed from the records): 117 calls US$0.074981; 253 calls US$0.150258; together US$0.225; record US$5.5749, 9,349 calls, 2 unknown, up US$0.225 from before TP-208. 43 of 43, 1.8 to 7.7 s. 101 of 101, no failed turn, no `429`; 6.2, 12.1, 12.2 s; without the queue 2.2, 4.4, 5.0 s.
- The table "With Claude Haiku" matches the three texts; "asked first" 4 of 9 is right; D7 (2 replies), D8 and D9 (2 replies) are as described. The server ran `0d0ec3af` (its own record line).

No `REVIEW.md` line proposed. **Growth-stops check:** not applicable to a test report.

## The acceptance report's paid items, Pass 2 — the fixes, 2027-01-01

**Reviewed:** the report's uncommitted diff again, whole, with the new lines read against each other and against Pass 1's evidence.

**Verdict: approve with suggestions.** The report can go to the owner. AP-1 to AP-6 are fixed; the two points below change no result.

CPG: considered, not relevant — a report checked against run records.

- **AP-1: fixed.** "In no language …" stands under the table and in "Not covered"; the English list of unshown steps no longer claims this one for English alone.
- **AP-2: fixed.** The verdict paragraph names D8, the unanswered question, the asking again, "in the chat's language" and "who only chatted".
- **AP-3: fixed.** D10 says 3 of 50, all Spanish, one list and two sentences, as in the record; it is in the AC-3 row, the TP-209 row and the count "D6 to D10".
- **AP-4: fixed.** Low, with 1 of 1,538 (1,394 + 43 + 101), the cause, and that no page showed it.
- **AP-5: fixed.** "Upper figures", 2 s.
- **AP-6: fixed.** The "headphones" remark is gone.
- **AC-19 row: fixed.** "partly shown", with what was not tried; see AP-7.

**New, minor**

- **AP-7 — "Still open" omits AC-19's second half** (read). The row now reads "partly shown", but the verdict paragraph lists as open only the look, the demo's removal and TP-207, so the owner would think all else is shown. *Fix:* add "and that another model can be chosen by configuration and checked, which was not tried".
- **AP-8 — D10 and D6 are filed under AC-3** (read), which is about opening the chat, keeping the conversation and a silent model. Neither fault breaks it, and the AC-3 row reads as if they did. *Fix:* D10 under AC-16 (how products are listed), D6 under no criterion ("—"), and move both out of the AC-3 row's "Open" cell. Take or leave.

## Feature close — the live specs and context files, 2027-01-01

**Reviewed:** the uncommitted close changes on `fdfa8b20` (`salesperson/docs/DESIGN.md`, the changed context files and READMEs, `falkor-chat/docs/DESIGN.md` and `SERVER.md`, `dashboard/` docs, the removal of `cyber-shop-demo/`, `system-units.json`), against the code at HEAD, the U10 row of plan §4 and the live-spec rules of root `AGENTS.md`. **Not reviewed:** the Cypher blocks and query text of `falkor-chat/docs/QUERIES.md` (another agent); `HISTORY.md` (not written yet, step 5); `REVIEW.md`, `falkor-chat/REVIEW.md` and `salesperson/REVIEW.md`, which changed or appeared while this check ran (step 4).

**Verdict: needs changes.** One live spec states a contract that is false (FC-1), and one item of U10 is not done (FC-2). Both are small edits. The rest of what was compared matches the code.

CPG: considered, not relevant — documents compared with the source they cite; `cpg_falkorchat` has no freshness marker.

### Blocker

- **FC-1 — `falkor-chat/docs/DESIGN.md` §1.3 still says the shop's model is pinned in the def** (line 78: "Storefront agent LLM — **Ministral-3-3B**, pinned in the `salesperson` def's `assistant` step `config.model`"). `proof_defs.py:42`: "`SALESPERSON_DEF` names no model since `v10`: the deployment chooses", and no step config has a `model` key (grep). The same change set says so in `falkor-chat/AGENTS.md` and `SERVER.md` §1.8, so the spec contradicts itself and a reader would look for the model in the wrong place. *Fix:* replace the row: the shop's model is the workspace's `agent`-kind choice (`scripts/set_shop_model.sh`, `SERVER.md` §1.8), `query_graph_data` inherits it, and `start_demo.sh` refuses without one. Check the "VRAM budget" row beside it: it holds for a local shop model only.

### Major

- **FC-2 — `BACKLOG.md` still has K-085 and K-089** (lines 303 and 354; the file is unchanged). U10 says to replace both by one item: closed on Haiku, and the §6 checks due before a local model is used. As it stands the backlog lists two open defects of the old model's replies, and K-085's "lead candidate" proposes what `CONTEXT` now does (`SERVER.md` §1.9). *Fix:* write the one item and remove the two.

### Minor

- **FC-3 — The live spec names `start_demo.sh` without the publication guard** (`salesperson/docs/DESIGN.md` §1). On live graphs that do not hold `salesperson@v10`, `seed_salesperson.sh` (lines 243 to 262) refuses, so the bring-up stops at its seeding step. `salesperson/README.md` "Status" says it; the spec does not. *Fix:* one clause in §1, to be removed together with the guard. At publication, that clause, the README's "Status", `falkor-chat/README.md` (the `FALKORCHAT_PUBLISH_DRAFT` paragraph) and the `seed_salesperson.sh` row of `falkor-chat/AGENTS.md` all change.
- **FC-4 — `falkor-chat/docs/DESIGN.md` §6.1 "Turn policy" omits one hold:** `add_to_cart` and `remove_from_cart` with a `quantity` that is not a valid one are held (`shop_turn.py` `before_call`). *Fix:* add it to the list.

### Checked and right

- **No document says the shop is published.** `salesperson/README.md` says "Built and not yet published"; the guard is described as in force in both `falkor-chat` context files.
- **`salesperson/docs/DESIGN.md`:** routes, header rule (categories with two or more products), front page, price format, storage keys, the click queue's 30 s, the 2 s polls, the 15 s note, the checkout and order texts and the presenter page agree with `salesperson/src`; the shop rules agree with `pricing.py`. No history in it.
- **`SERVER.md` §1.4:** the sixteen routes, their credentials, request bounds and refusals agree with `storefront_api.py`; the shop's retry agrees with `retry.py`, the test record's block with `modelconfig.py` and `spend.py`, the history split with `executor.py`.
- **Dashboard docs:** the `shop-spend` check's finding kinds, titles, detail keys, read mode and failure class agree with `checks/shop_spend.py`.
- **Context files:** no new line over 700 characters; two long lines of `falkor-chat/AGENTS.md` are gone. Words: root 3,629 → 3,655, `falkor-chat` 3,217 → 3,036, `salesperson` 940 → 946, `dashboard` 946 → 980 (the first two were over 2,500 before).
- **AC-17:** the folder does not exist; `git grep -l cyber-shop-demo` (without the folder) lists only files the plan's row allows. The committed golden list is right: in a scratch clone with the folder removed and the new `system-units.json`, `cpg/tests/test_units.py` gives 93 passed. In the working tree, before the commit, its golden test fails (1 failed, 92 passed), because the deletion is not staged and `git ls-files` still lists the folder; it turns green with the commit's `git rm`.
- **The whole `cpg` suite is not established.** Two runs collected with two files left out stopped early: in the tree, by a 10-minute limit at 44%; in the scratch clone, when the temporary volume hit its disk quota. Both had failures, not attributed except one, `tests/test_ac14_recall_v3_data.py::test_the_sample_log_has_31_tries_30_truth_and_the_one_recorded_skip`, which fails in the tree too and was not compared with a run before this change. Collection of all of `tests/` also stops on `tests/fixtures/childcov` (`CHILDCOV_PY` unset) and `tests/test_ts_tests_staging.py`. No test file other than `test_units.py` reads `system-units.json` (grep). So AC-17's "`cpg` tests green" rests on the golden test only; run the suite in the usual environment before the commit.

## Feature close, Pass 2 — the fixes and the publication guard's removal, 2027-01-01

**Reviewed:** the uncommitted tree for FC-1 to FC-4, the removal of the guard from `seed_salesperson.sh` and of its test, the `proof_defs.py` comment, and the new text in `falkor-chat/AGENTS.md`, `README.md`, `salesperson/` and `BACKLOG.md`.

**Verdict: approve.** No new finding in the repository.

CPG: considered, not relevant — a shell block, documents and one comment.

- **FC-1: fixed.** `falkor-chat/docs/DESIGN.md` §1.3 names the workspace's `step`-kind choice, as `SERVER.md` §1.8 and `set_shop_model.sh` do (the `agent` kind my fix line named was wrong). No "Ministral" is left in the two specs or the changed context files.
- **FC-2: fixed.** K-085 and K-089 are replaced by `GAL-I02-K0115`, linked to both in the registry. "Closed on Haiku" agrees with the run report (scripts S6 and S7 without a fault, the one wrong cart change a removal), and "the checks of plan §6" are there.
- **FC-3: superseded.** The guard is gone, so the spec needs no clause.
- **FC-4: fixed.** §6.1 lists the quantity hold as `shop_turn.before_call` has it.
- **Publication.** `./scripts/verify_salesperson.sh demo` (read-only) gave OK: `salesperson@v10` and `order-fulfillment@v1` are in `reference` and `ws:demo`, in sync. Its config check compares each stored step config with the shipped constant, so the documents' "published" and the comment's "a change of the wording needs a new version" hold.
- **Removal.** `bash -n` passes. With a stub `redis-cli` and fake services, no database, the script publishes both defs into `reference` and `ws:demo` with no switch set. No code, test or live document still names the draft file or `FALKORCHAT_PUBLISH_DRAFT`.
- **This machine's shop.** `salesperson/README.md` agrees with the running unit: `127.0.0.1:8001` only, transient, `Restart=no`, and the two scripts as described. `GET /shop` and the catalogue answer.
- **Outside the repository (nit):** `~/.local/state/graphmind-ai-lab/shop/run.sh` still exports `FALKORCHAT_PUBLISH_DRAFT=1`, which nothing reads now; drop the line at the next edit.

**Not run:** the server suite (no private container named; no test of a changed line is left) and the `cpg` suite (another agent). Pass 1's two notes on the `cpg` suite and the `git rm` of `cyber-shop-demo/` stand until that run and the commit.
