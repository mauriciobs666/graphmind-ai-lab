"""B1: ``ccg.engine.anchors.resolve_change`` (``docs/plans/connected-code-graph-p3.md`` §3.2): the symbols whose owned regions meet the changed old-side lines, the
lines no symbol owns ("not mapped"), what is new, what is deleted, and the refusal of a base that was not what was built. Offline over a scripted reader."""
from __future__ import annotations

import pytest
from engine_helpers import ScriptedReader

from ccg import change
from ccg.change import FileChange
from ccg.engine import anchors as A

U1, U2 = "1" * 32, "2" * 32
C_BUILT = "a" * 40
SYM = {  # symbolId: (qname, start, end, ownedRegions)
    "s" * 31 + "1": ("m.f", 2, 10, (2, 4, 8, 10)),           # owns 2-4 and 8-10; a nested symbol owns 5-7
    "s" * 31 + "2": ("m.f.inner", 5, 7, (5, 7)),
    "s" * 31 + "3": ("m.g", 20, 25, None),                    # no owned regions: its span
}


def _sym_rows(params):
    return [(sid, q, a, b, regions, 0) for sid, (q, a, b, regions) in SYM.items()]


def reader(*, mapped=("m.py",), skipped=None, built=C_BUILT, root="svc"):
    def file_by_path(p):
        return [("f" * 32, U1)] if p["path"] in mapped else []

    def skipped_by_path(p):
        return [(U2, skipped[p["path"]])] if skipped and p["path"] in skipped else []

    def units(p):
        return [(u, "repo-a", root, "python", "fresh", built, "2026-11-01T10:00:00Z", None, None, True) for u in p["ids"] if u == U1]

    return ScriptedReader({"repo_exists": [("repo-a",)], "file_by_path": file_by_path, "skipped_by_path": skipped_by_path,
                           "symbols_of_file": _sym_rows, "units": units})


def fc(path="m.py", removed=(), inserts=(), **kw):
    return FileChange(path, kw.pop("new_path", path), tuple(removed), tuple(inserts), **kw)


def yes(root, built, files):
    return True


def resolve(r, files, matches=yes):
    return A.resolve_change(r, "repo-a", files, matches)


def qnames(res):
    return sorted(a.qname for a in res.anchors)


def test_a_removed_line_in_an_owned_region_anchors_that_symbol_only():
    res = resolve(reader(), [fc(removed=[3])])
    assert qnames(res) == ["m.f"] and res.not_mapped == () and res.new == () and res.deleted == ()
    (a,) = res.anchors
    assert (a.repo_id, a.path, a.unit_id, a.line_start, a.line_end) == ("repo-a", "m.py", U1, 2, 10)


def test_a_line_of_a_nested_symbol_anchors_the_nested_one_not_its_parent():
    assert qnames(resolve(reader(), [fc(removed=[6])])) == ["m.f.inner"]


def test_a_symbol_without_owned_regions_is_owned_through_its_span():
    assert qnames(resolve(reader(), [fc(removed=[22])])) == ["m.g"]


def test_several_changed_lines_give_each_symbol_once_in_a_stable_order():
    res = resolve(reader(), [fc(removed=[3, 4, 22, 9, 6])])
    assert qnames(res) == ["m.f", "m.f.inner", "m.g"]
    assert [a.symbol_id for a in res.anchors] == sorted(a.symbol_id for a in res.anchors)


def test_a_removed_line_no_symbol_owns_is_not_mapped_with_its_line():
    res = resolve(reader(), [fc(removed=[1, 3, 15])])
    assert qnames(res) == ["m.f"]
    (nm,) = res.not_mapped
    assert (nm.path, nm.state, nm.lines) == ("m.py", "no-symbol", (1, 15))


def test_a_file_the_graph_skipped_is_not_mapped_with_the_reason():
    res = resolve(reader(skipped={"gen.py": "vendored"}), [fc("gen.py", removed=[1])])
    (nm,) = res.not_mapped
    assert (nm.path, nm.state, nm.reason) == ("gen.py", "not mapped", "vendored") and res.anchors == ()


def test_a_file_the_graph_has_never_seen_is_not_found():
    res = resolve(reader(), [fc("README.md", removed=[1])])
    (nm,) = res.not_mapped
    assert (nm.path, nm.state) == ("README.md", "not found")


def test_lines_inserted_inside_a_symbol_anchor_that_symbol():
    res = resolve(reader(), [fc(inserts=[(3, 2)])])                  # between old lines 3 and 4, both owned by m.f
    assert qnames(res) == ["m.f"] and res.new == ()


def test_lines_inserted_between_symbols_are_new_not_analysed():
    res = resolve(reader(), [fc(inserts=[(12, 4)])])
    assert res.anchors == ()
    (n,) = res.new
    assert (n.path, n.kind, n.after_line, n.count) == ("m.py", "lines", 12, 4)


def test_lines_inserted_right_after_a_symbol_end_are_new_not_part_of_it():
    assert [n.after_line for n in resolve(reader(), [fc(inserts=[(10, 1)])]).new] == [10]


def test_text_inserted_into_a_replaced_run_does_not_also_count_as_new():
    res = resolve(reader(), [fc(removed=[3], inserts=[(3, 2)])])
    assert qnames(res) == ["m.f"] and res.new == ()


@pytest.mark.parametrize("removed,inserts", [([10], [(10, 2)]), ([20], [(19, 1)])])
def test_text_inserted_at_either_edge_of_a_replaced_run_is_part_of_it(removed, inserts):
    res = resolve(reader(), [fc(removed=removed, inserts=inserts)])
    assert res.new == ()


def test_an_added_file_is_new_and_needs_no_snapshot_match():
    calls = []
    res = resolve(reader(), [FileChange(None, "n.py", (), ((0, 3),))], matches=lambda *a: calls.append(a) or False)
    (n,) = res.new
    assert (n.path, n.kind, n.count) == ("n.py", "file", 3) and calls == [] and res.anchors == ()


def test_a_deleted_file_walks_all_its_symbols_and_reports_them_deleted():
    res = resolve(reader(), [FileChange("m.py", None, tuple(range(1, 31)))])
    assert qnames(res) == ["m.f", "m.f.inner", "m.g"]
    assert sorted(a.qname for a in res.deleted) == ["m.f", "m.f.inner", "m.g"]


def test_a_symbol_whose_every_line_was_removed_is_deleted_and_one_partly_changed_is_not():
    res = resolve(reader(), [fc(removed=[20, 21, 22, 23, 24, 25, 3])])
    assert qnames(res) == ["m.f", "m.g"]
    assert [a.qname for a in res.deleted] == ["m.g"]


def test_the_match_is_asked_once_per_changed_unit_with_its_root_built_commit_and_files():
    asked = []
    resolve(reader(), [fc(removed=[3]), fc(removed=[4])], matches=lambda root, built, files: asked.append((root, built, [f.path for f in files])) or True)
    assert asked == [("svc", C_BUILT, ["m.py", "m.py"])]


def test_a_unit_that_does_not_match_the_base_refuses_with_base_not_built_naming_it():
    with pytest.raises(A.BaseNotBuilt) as e:
        resolve(reader(), [fc(removed=[3])], matches=lambda *a: False)
    assert e.value.units == ((U1, "svc"),) and "refresh" in str(e.value) and "preview" in str(e.value)


def test_a_changed_unit_with_no_recorded_build_commit_refuses():
    with pytest.raises(A.BaseNotBuilt):
        resolve(reader(built=None), [fc(removed=[3])])


def test_nothing_is_refused_when_only_unmapped_files_changed():
    assert resolve(reader(), [fc("README.md", removed=[1])], matches=lambda *a: False).anchors == ()


def test_a_binary_file_is_not_mapped_by_lines():
    res = resolve(reader(), [FileChange("m.py", "m.py", binary=True)])
    (nm,) = res.not_mapped
    assert (nm.path, nm.state, nm.reason) == ("m.py", "binary", None) and res.anchors == ()


def test_an_unknown_repo_is_an_error_before_any_read():
    r = ScriptedReader({"repo_exists": []})
    with pytest.raises(A.UnknownRepo):
        A.resolve_change(r, "repo-a", [fc(removed=[1])], yes)
    assert r.names() == ["repo_exists"]


def test_no_files_changed_is_an_empty_resolution():
    res = resolve(reader(), [])
    assert (res.anchors, res.new, res.not_mapped, res.deleted) == ((),) * 4


# ------------------------------------------------------------------------------------------------------------------ B6 M-2: a pure rename is not dropped

def test_a_renamed_file_with_no_changed_line_walks_its_old_symbols_as_deleted_and_lists_the_new_path_as_new():
    (rn,) = change.parse_diff("diff --git a/m.py b/moved.py\nsimilarity index 100%\nrename from m.py\nrename to moved.py\n")
    asked = []
    res = resolve(reader(), [rn], matches=lambda root, built, files: asked.append([f.path for f in files]) or True)
    assert qnames(res) == ["m.f", "m.f.inner", "m.g"] and sorted(a.qname for a in res.deleted) == ["m.f", "m.f.inner", "m.g"]
    assert [(n.path, n.kind) for n in res.new] == [("moved.py", "renamed-file")]
    assert asked == [["m.py"]]                                                  # the unit's match is still asked, with the rename entry


def test_a_pure_rename_of_a_file_whose_unit_is_not_the_built_one_is_refused():
    (rn,) = change.parse_diff("diff --git a/m.py b/moved.py\nsimilarity index 100%\nrename from m.py\nrename to moved.py\n")
    with pytest.raises(A.BaseNotBuilt):
        resolve(reader(), [rn], matches=lambda *a: False)


def test_a_rename_of_an_unmapped_file_is_not_mapped():
    (rn,) = change.parse_diff("diff --git a/README.md b/DOC.md\nsimilarity index 100%\nrename from README.md\nrename to DOC.md\n")
    res = resolve(reader(), [rn])
    assert res.anchors == () and [(n.path, n.state) for n in res.not_mapped] == [("README.md", "not found")]
