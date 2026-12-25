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

*(review in progress, 2026-12-25; verdict and mutant results follow)*

So far, run on the frozen copy: 62 own probes pass (random interleavings, threads, money, query texts equal the graph note's).
