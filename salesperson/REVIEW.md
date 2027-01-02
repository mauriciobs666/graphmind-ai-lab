# salesperson — review standing instructions

## Always check

- A test that a web font is in use does not rest on `document.fonts.check()`, which answers `true` for an undeclared family; delete the `@font-face` rule and the test must fail.
- An overlay or menu whose open state is tied to the location is tested with Back after a choice, and with a link that changes only the query. A menu fixed to a sticky header is opened at 667x375 and its last entry must be reachable.
- A field that corrects itself when it loses the focus is tested by typing a bad value and clicking the submit button directly, not only with Enter; the click finds the value already corrected (P-1).
- A page or part that shows new text is opened at a 24 px browser font on 320, 360 and 390 px in all three languages; a header-only or list-only check is a bound, not proof (P-3).
- A button that disappears when pressed (retry, close, dismiss) is pressed with the keyboard, and `document.activeElement` is then not the document body (Y-1).
- An error that ends a session is tested with an answer that arrives after another session has begun; it may end only the one whose credential was refused (Y-3).
- A message that answers a tap on a phone is checked with the keyboard open (screen about 290 px lower), at 320 and 360 px (Y-2).
- A check whether a write arrived compares ids known before it, never only the text; it is tested with the same text sent twice.
- A guard against sending twice is tested with two events in one task (two `fireEvent` in a row), not with typing that waits between keys; a guard that reads a library's `isPending` from the last drawing does not hold (Z-2).
- A note that says something did not happen is tested with that thing happening afterwards; the note must go (Z-1).
- A view that makes a history step only on a phone is opened wide and then made narrow, and the reverse, each followed by Back (Z-3).
- A browser test that is repaired by waiting is run at least 15 times on a busy machine; a value that never arrives is a fault of the page, not of the test (ZZ-2).
- A page that shows a fact of a past event (an order's price, address, date) is tested with the present value changed afterwards (ZZ-1, ZZ-8).
- Where a press replaces a button by a question, press twice quickly with the button at the foot of a phone screen, also after any change that scrolls or moves the question: the second press must not land on the answer that acts (ZZ-12).
- When a route gets a new required field, run the new page against the previous server and the old page against the new one, and read what each page says (ZZ-14).
