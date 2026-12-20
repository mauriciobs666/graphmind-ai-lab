"""The subject rule over every real review file, against an expectation computed another way.

The independent side is `tests/live/measure_waiting.py`: `grep` for the `Reviews:` headers,
`head` for the cited paths, `glob` for the slug rule. It shares no code with the function under
test, so a bug in either shows as a difference.
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

from dashboard.checks.waiting import has_plan, resolve_subject, reviews_index

REPO = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).parent / "live" / "measure_waiting.py"

pytestmark = pytest.mark.skipif(shutil.which("grep") is None, reason="needs grep")


def load_independent():
    spec = importlib.util.spec_from_file_location("measure_waiting", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def real_reviews(independent) -> list[str]:
    return sorted(
        f"{d}/{p.name}"
        for d in independent.doc_dirs(REPO, ("reviews",))
        for p in (REPO / d).glob("*.md")
    )


@pytest.fixture(scope="module")
def independent():
    return load_independent()


def test_every_real_review_resolves_to_the_same_subject_as_the_independent_script(independent):
    reviews = real_reviews(independent)
    assert len(reviews) >= 200, "the corpus must be the real review set"
    index_fn = reviews_index(REPO)
    index_ind = independent.independent_index(REPO)
    differences = []
    resolved = 0
    for review in reviews:
        mine = resolve_subject(REPO, review, index_fn)
        step, paths = independent.independent_subject(REPO, review, index_ind)
        resolved += step is not None
        if (mine.step, set(mine.paths)) != (step, paths):
            differences.append((review, (mine.step, sorted(mine.paths)), (step, sorted(paths))))
    assert differences == []
    assert resolved >= 50, "most reviews have a findable subject; a rule that finds none is broken"


def test_the_statuses_the_function_reads_equal_the_ones_grep_reads(independent):
    index = reviews_index(REPO)
    wrong = []
    for review in real_reviews(independent):
        mine = resolve_subject(REPO, review, index)
        for path, status in zip(mine.paths, mine.statuses):
            if (status or "").lower() != (independent.status_token(REPO, path) or ""):
                wrong.append((path, status, independent.status_token(REPO, path)))
    assert wrong == []
    assert index  # the inverse index is not empty on the real tree


def test_every_real_ready_for_design_requirement_agrees_with_the_independent_plan_check(
    independent,
):
    ready = independent.ready_on_disk(REPO)
    assert len(ready) >= 3
    assert [r for r in ready if has_plan(REPO, r) != independent.has_plan(REPO, r)] == []
