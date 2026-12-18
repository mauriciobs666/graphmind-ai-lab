"""B6 B-1 (``docs/plans/connected-code-graph-p3.md`` §3.2 "With preview"): a change read on a preview's two graphs. Changed lines map to old regions in the base graph and to
new regions (the diff's added lines) in the head graph; a symbol the base meets and the head no longer has is walked on the base. Offline over scripted readers."""
from __future__ import annotations

from engine_helpers import ScriptedReader

from ccg import change
from ccg.change import FileChange
from ccg.engine import anchors as A

U1 = "1" * 32
BUILT = "a" * 40
F, G_, H_ = "f" * 31 + "1", "f" * 31 + "2", "f" * 31 + "3"


def graph(symbols, *, mapped=("m.py",)):
    """A reader of one side: ``symbols`` is ``{symbolId: (qname, start, end)}`` of ``m.py`` (path-independent: the same rows for every mapped path)."""
    rows = [(sid, q, a, b, None, 0) for sid, (q, a, b) in symbols.items()]
    return ScriptedReader({"repo_exists": [("repo-a",)], "file_by_path": lambda p: [("e" * 32, U1)] if p["path"] in mapped else [], "skipped_by_path": [],
                           "symbols_of_file": lambda p: rows if p["path"] in mapped else [],
                           "units": lambda p: [(u, "repo-a", "", "python", "fresh", BUILT, "2026-11-01T10:00:00Z", None, None, True) for u in p["ids"] if u == U1]})


yes = lambda root, built, files: True            # noqa: E731


def sides(base, head, files, base_matches=yes, head_matches=yes):
    return A.resolve_change_sides(base, head, "repo-a", files, base_matches, head_matches)


def names(anchors):
    return sorted(a.qname for a in anchors)


BASE = {F: ("m.f", 1, 10), G_: ("m.g", 12, 20), H_: ("m.h", 22, 30)}


def test_a_symbol_the_head_still_has_is_walked_on_the_head_with_its_head_lines_and_one_the_head_lost_on_the_base():
    head = {F: ("m.f", 1, 12), H_: ("m.h", 24, 32)}                              # m.g was deleted (lines 12-20); m.f grew by two lines
    removed = FileChange("m.py", "m.py", tuple(range(12, 21)))
    res = sides(graph(BASE), graph(head), [removed])
    assert names(res.head) == [] and names(res.base) == ["m.g"] and names(res.deleted) == ["m.g"]
    res = sides(graph(BASE), graph(head), [FileChange("m.py", "m.py", (5,), (), (), False, (5,))])       # line 5 rewritten inside m.f
    assert names(res.head) == ["m.f"] and (res.head[0].line_start, res.head[0].line_end) == (1, 12) and res.base == ()


def test_a_symbol_whose_lines_were_only_removed_still_exists_in_the_head_and_is_walked_there():
    head = {F: ("m.f", 1, 8), G_: ("m.g", 10, 18), H_: ("m.h", 20, 28)}
    res = sides(graph(BASE), graph(head), [FileChange("m.py", "m.py", (4, 5))])  # two lines out of m.f, none added
    assert names(res.head) == ["m.f"] and res.base == ()


def test_added_lines_are_mapped_on_the_head_graph_not_by_their_old_position():
    head = {F: ("m.f", 1, 10), "f" * 31 + "9": ("m.new", 40, 50)}                 # a new function at head lines 40-50
    files = [FileChange("m.py", "m.py", (), ((30, 11),), (), False, tuple(range(40, 51)))]
    res = sides(graph({F: ("m.f", 1, 10)}), graph(head), files)
    assert names(res.head) == ["m.new"] and names(res.added) == ["m.new"] and res.base == ()


def test_added_lines_no_head_symbol_owns_are_not_mapped_on_the_head_side_and_old_ones_on_the_base_side():
    files = [FileChange("m.py", "m.py", (11,), ((11, 1),), (), False, (11,))]
    res = sides(graph(BASE), graph(BASE), files)
    assert [(n.path, n.state, n.lines) for n in res.not_mapped] == [("m.py", "no-symbol", (11,))]
    assert [(n.path, n.state, n.lines) for n in res.not_mapped_head] == [("m.py", "no-symbol", (11,))]


def test_a_moved_file_walks_the_old_symbols_on_the_base_and_the_new_ones_on_the_head():
    files = [FileChange("m.py", "moved.py")]
    res = sides(graph(BASE), graph({G_: ("m.g", 1, 5)}, mapped=("moved.py",)), files)
    assert names(res.base) == ["m.f", "m.h"] and names(res.head) == ["m.g"]           # m.g is also in the head file: not a base-only symbol
    assert names(res.added) == ["m.g"]


def test_each_side_is_matched_against_its_own_graph_and_a_mismatch_on_either_refuses():
    import pytest
    files = [FileChange("m.py", "m.py", (5,), (), (), False, (5,))]
    asked = {"base": 0, "head": 0}

    def count(side, ok):
        def m(root, built, fs):
            asked[side] += 1
            return ok
        return m
    sides(graph(BASE), graph(BASE), files, count("base", True), count("head", True))
    assert asked == {"base": 1, "head": 1}
    with pytest.raises(A.BaseNotBuilt):
        sides(graph(BASE), graph(BASE), files, count("base", False), count("head", True))
    with pytest.raises(A.BaseNotBuilt):
        sides(graph(BASE), graph(BASE), files, count("base", True), count("head", False))


def test_a_deleted_file_has_no_head_side_and_every_symbol_is_walked_on_the_base():
    res = sides(graph(BASE), graph({}, mapped=()), [FileChange("m.py", None, tuple(range(1, 31)))])
    assert names(res.base) == ["m.f", "m.g", "m.h"] and res.head == ()


def test_an_added_file_is_analysed_on_the_head_and_needs_no_base():
    res = sides(graph({}, mapped=()), graph({F: ("n.f", 1, 3)}, mapped=("n.py",)), [FileChange(None, "n.py", (), ((0, 3),), (), False, (1, 2, 3))])
    assert names(res.head) == ["n.f"] and names(res.added) == ["n.f"] and res.base == ()
