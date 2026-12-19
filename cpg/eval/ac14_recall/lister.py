"""The lister: reads every ``possibleTestsWindow`` page of one ``tests-for-change`` request until nothing is after the page.

Plan `docs/plans/connected-code-graph-p3-tests-recall.md` 2.1/2.2. ``ask(request) -> answer`` is injected (the CLI in ``score.py``,
a fake in tests). It aborts on a changed ``stamp`` (the snapshot moved between pages) and on a page that lists no ``possible`` test
while tests remain after it (no progress would loop forever).
"""
from __future__ import annotations

import copy
from typing import Any, Callable

WINDOW_LIMIT = 2000  # TESTS_WINDOW_MAX of the plan
MAX_PAGES = 1000


class ListerError(RuntimeError):
    """The pages cannot be read as one listing."""


def list_all(ask: Callable[[dict[str, Any]], dict[str, Any]], request: dict[str, Any], limit: int = WINDOW_LIMIT) -> dict[str, Any]:
    """{"stamp", "tests": every test of every page (confirmed once, from page 0), "pages": n, "possibleTotal": int|None}."""
    stamp = None
    tests: list[dict[str, Any]] = []
    offset = 0
    total = None
    for page in range(MAX_PAGES):
        req = copy.deepcopy(request)
        req["possibleTestsWindow"] = {"offset": offset, "limit": limit}
        doc = ask(req)
        if "testMap" not in doc:
            raise ListerError(f"page {page}: the answer has no testMap: {str(doc)[:200]}")
        if stamp is None:
            stamp = doc["stamp"]
        elif doc["stamp"] != stamp:
            raise ListerError(f"page {page}: the stamp changed between pages (snapshot moved); discard the listing")
        tm = doc["testMap"]
        total = tm.get("possibleTestsTotal", total)
        tests.extend(tm["tests"])
        after = tm.get("possibleTestsNotListed", 0)
        if after == 0:
            return {"stamp": stamp, "tests": tests, "pages": page + 1, "possibleTotal": total}
        listed = sum(1 for t in tm["tests"] if t["status"] == "possible")
        if listed == 0:
            raise ListerError(f"page {page}: {after} tests remain after the page but it lists none; refusing to loop")
        offset += listed
    raise ListerError(f"more than {MAX_PAGES} pages")
