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
