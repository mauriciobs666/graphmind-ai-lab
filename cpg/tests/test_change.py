"""B1 (``docs/plans/connected-code-graph-p3.md`` §3.2): the change input. Diff and patch text parsed into changed old-side lines, commit ranges read through
``ccg.gitsafe``, the merge base, and the two ``the base must be what was built`` checks. Every repository is built in ``tmp_path``."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from ccg import change
from ccg.change import ChangeError, FileChange

DIFF = """\
diff --git a/m.py b/m.py
index 1111111..2222222 100644
--- a/m.py
+++ b/m.py
@@ -3,2 +3,3 @@ def a():
 keep3
-old4
+new4
+new4b
@@ -10,0 +12,2 @@
+added after 10
+another
diff --git a/gone.py b/gone.py
deleted file mode 100644
index 3333333..0000000
--- a/gone.py
+++ /dev/null
@@ -1,2 +0,0 @@
-x
-y
diff --git a/fresh.py b/fresh.py
new file mode 100644
index 0000000..4444444
--- /dev/null
+++ b/fresh.py
@@ -0,0 +1,2 @@
+p
+q
"""


def by_path(files):
    return {f.old_path or f.new_path: f for f in files}


def test_a_modified_file_lists_its_removed_old_lines_and_where_text_was_inserted():
    f = by_path(change.parse_diff(DIFF))["m.py"]
    assert (f.status, f.old_path, f.new_path) == ("modified", "m.py", "m.py")
    assert f.removed == (4,)
    assert f.inserts == ((4, 2), (10, 2))                      # two lines after old line 4 (a replacement), two after old line 10
    assert dict(f.old_lines) == {3: "keep3", 4: "old4"}


def test_a_deleted_file_removes_every_old_line_and_an_added_file_only_inserts():
    files = by_path(change.parse_diff(DIFF))
    assert (files["gone.py"].status, files["gone.py"].removed, files["gone.py"].new_path) == ("deleted", (1, 2), None)
    assert (files["fresh.py"].status, files["fresh.py"].removed, files["fresh.py"].old_path, files["fresh.py"].inserts) == ("added", (), None, ((0, 2),))


def test_a_removed_line_that_looks_like_a_file_header_stays_a_removed_line():
    text = "diff --git a/a.md b/a.md\n--- a/a.md\n+++ b/a.md\n@@ -1,2 +1,1 @@\n--- not a header\n kept\n"
    (f,) = change.parse_diff(text)
    assert f.removed == (1,) and dict(f.old_lines)[1] == "-- not a header"


def test_a_no_newline_marker_is_not_a_line():
    text = "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-one\n\\ No newline at end of file\n+two\n"
    (f,) = change.parse_diff(text)
    assert f.removed == (1,) and f.inserts == ((1, 1),)


def test_a_plain_unified_diff_without_a_git_header_parses():
    (f,) = change.parse_diff("--- a/x.py\t2020-01-01\n+++ b/x.py\t2020-01-02\n@@ -2 +2 @@\n-a\n+b\n")
    assert f.old_path == "x.py" and f.removed == (2,)


def test_a_quoted_path_is_unquoted():
    text = 'diff --git "a/s\\303\\274.py" "b/s\\303\\274.py"\n--- "a/s\\303\\274.py"\n+++ "b/s\\303\\274.py"\n@@ -1 +1 @@\n-a\n+b\n'
    (f,) = change.parse_diff(text)
    assert f.old_path == "sü.py"


def test_a_binary_file_is_flagged_not_parsed():
    (f,) = change.parse_diff("diff --git a/i.png b/i.png\nindex 1..2 100644\nBinary files a/i.png and b/i.png differ\n")
    assert f.binary and f.removed == () and f.old_path == "i.png"


def test_a_mode_only_change_has_no_lines():
    (f,) = change.parse_diff("diff --git a/r.sh b/r.sh\nold mode 100644\nnew mode 100755\n")
    assert f.removed == () and f.inserts == () and not f.binary


@pytest.mark.parametrize("bad", [
    "--- a/../x.py\n+++ b/../x.py\n@@ -1 +1 @@\n-a\n+b\n",                 # leaves the repository
    "--- a//etc/x.py\n+++ b//etc/x.py\n@@ -1 +1 @@\n-a\n+b\n",             # absolute
    "--- a/x.py\n+++ b/x.py\n@@ -1,3 +1 @@\n-a\n",                           # a hunk that ends early
    "--- a/x.py\n+++ b/x.py\n@@ nonsense @@\n-a\n",                          # a header that is not one
    "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\nGARBAGE\n",               # text after the last hunk
    "@@ -1 +1 @@\n-a\n+b\n",                                                 # a hunk before any file
    "--- a/x\0y\n+++ b/x\0y\n@@ -1 +1 @@\n-a\n+b\n",                         # NUL
    "--- x.py\n+++ x.py\n@@ -1 +1 @@\n-a\n+b\n",                               # no a/ b/ prefix: the path would be a guess
    "--- a/./x.py\n+++ b/./x.py\n@@ -1 +1 @@\n-a\n+b\n",                       # not normalized: it would not match a stored path
    "--- a/x//y.py\n+++ b/x//y.py\n@@ -1 +1 @@\n-a\n+b\n",
])
def test_unusable_patch_text_is_a_change_error(bad):
    with pytest.raises(ChangeError):
        change.parse_diff(bad)


def test_a_patch_too_large_is_refused():
    with pytest.raises(ChangeError):
        change.parse_diff("x" * (change.MAX_DIFF_BYTES + 1))


def test_text_that_is_no_diff_at_all_is_a_change_error():
    with pytest.raises(ChangeError):
        change.parse_diff("hello\n")


# ------------------------------------------------------------------------------------------------------------------ git

def _env(home: Path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(HOME=str(home), GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")
    return env


class Repo:
    """A throwaway repository: ``commit(files)`` writes and commits, returns the sha."""

    def __init__(self, path: Path):
        self.path, self.env = path, _env(path.parent)
        path.mkdir()
        self.git("init", "-q", "-b", "main")

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.path), *args], check=True, capture_output=True, text=True, env=self.env).stdout.strip()

    def commit(self, files: dict, *, delete=()):
        for rel, text in files.items():
            p = self.path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        for rel in delete:
            (self.path / rel).unlink()
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "c")
        return self.git("rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path / "r")


def test_a_commit_range_gives_the_old_side_lines_of_every_changed_file(repo):
    c1 = repo.commit({"m.py": "a\nb\nc\nd\n", "gone.py": "x\n", "keep.py": "k\n"})
    c2 = repo.commit({"m.py": "a\nB\nc\nd\nnew\n", "fresh.py": "f\n"}, delete=["gone.py"])
    files = by_path(change.range_changes(repo.path, c1, c2))
    assert set(files) == {"m.py", "gone.py", "fresh.py"}
    assert files["m.py"].removed == (2,) and files["m.py"].inserts == ((2, 1), (4, 1))
    assert files["gone.py"].status == "deleted" and files["gone.py"].removed == (1,)
    assert files["fresh.py"].status == "added"


def test_a_rename_is_a_deleted_old_path_and_an_added_new_path(repo):
    c1 = repo.commit({"old.py": "a\nb\n"})
    repo.git("mv", "old.py", "new.py")
    repo.git("commit", "-q", "-m", "mv")
    files = by_path(change.range_changes(repo.path, c1, repo.git("rev-parse", "HEAD")))
    assert files["old.py"].status == "deleted" and files["new.py"].status == "added"


def test_a_repository_that_asks_for_other_diff_prefixes_is_read_the_same(repo):
    c1 = repo.commit({"m.py": "a\n"})
    repo.git("config", "diff.noprefix", "true")
    repo.git("config", "diff.mnemonicPrefix", "true")
    c2 = repo.commit({"m.py": "b\n"})
    (f,) = change.range_changes(repo.path, c1, c2)
    assert f.old_path == "m.py" and f.removed == (1,)


def test_a_file_with_an_odd_name_is_read(repo):
    c1 = repo.commit({"sp ace/ünï.py": "a\n"})
    c2 = repo.commit({"sp ace/ünï.py": "b\n"})
    (f,) = change.range_changes(repo.path, c1, c2)
    assert f.old_path == "sp ace/ünï.py"


def test_the_merge_base_of_a_branch_is_where_it_left_the_trunk(repo):
    c1 = repo.commit({"a": "1\n"})
    repo.git("checkout", "-q", "-b", "feat")
    repo.commit({"a": "2\n"})
    feat = repo.git("rev-parse", "HEAD")
    repo.git("checkout", "-q", "main")
    main2 = repo.commit({"b": "1\n"})
    assert change.merge_base(repo.path, main2, feat) == c1
    assert change.merge_base(repo.path, "main", "feat") == c1


@pytest.mark.parametrize("rev", ["", "-x", "--output=evil", "no-such-ref", "a\0b"])
def test_an_unusable_revision_is_a_change_error(repo, rev):
    repo.commit({"a": "1\n"})
    with pytest.raises(ChangeError):
        change.resolve_commit(repo.path, rev)


def test_unrelated_histories_have_no_merge_base(repo):
    a = repo.commit({"a": "1\n"})
    repo.git("checkout", "-q", "--orphan", "other")
    repo.git("rm", "-rfq", ".")
    b = repo.commit({"b": "1\n"})
    with pytest.raises(ChangeError):
        change.merge_base(repo.path, a, b)


def test_a_range_diff_does_not_run_a_repository_diff_driver(repo, tmp_path):
    marker = tmp_path / "ran"
    c1 = repo.commit({"m.py": "a\n", ".gitattributes": "*.py diff=evil\n"})
    repo.git("config", "diff.evil.command", f"touch {marker}")
    repo.git("config", "diff.evil.textconv", f"touch {marker}; cat")
    c2 = repo.commit({"m.py": "b\n"})
    change.range_changes(repo.path, c1, c2)
    assert not marker.exists()


# ------------------------------------------------------------------------------------------------------------------ the base must be what was built

def test_a_unit_matches_when_its_tree_at_the_base_is_its_built_tree(repo):
    c1 = repo.commit({"svc/a.py": "1\n", "other/b.py": "1\n"})
    c2 = repo.commit({"other/b.py": "2\n"})                                      # does not touch svc
    assert change.unit_matches(repo.path, c2, c1, "svc") is True                 # built at c1, asked at base c2: svc's tree is the same
    assert change.unit_matches(repo.path, c2, c1, "other") is False
    assert change.unit_matches(repo.path, c2, c1, ".") is False


def test_a_unit_that_does_not_exist_at_one_side_does_not_match(repo):
    c1 = repo.commit({"a/x.py": "1\n"})
    c2 = repo.commit({"b/y.py": "1\n"})
    assert change.unit_matches(repo.path, c2, c1, "b") is False
    assert change.unit_matches(repo.path, c1, c2, "b") is False


def test_a_built_commit_the_clone_does_not_have_does_not_match(repo):
    c1 = repo.commit({"a/x.py": "1\n"})
    assert change.unit_matches(repo.path, c1, "f" * 40, "a") is False


def test_a_patch_matches_the_built_blob_when_its_old_side_lines_are_there(repo):
    built = repo.commit({"m.py": "a\nb\nc\n"})
    (f,) = change.parse_diff("--- a/m.py\n+++ b/m.py\n@@ -1,3 +1,3 @@\n a\n-b\n+B\n c\n")
    assert change.patch_matches(repo.path, built, f) is True
    (g,) = change.parse_diff("--- a/m.py\n+++ b/m.py\n@@ -1,3 +1,3 @@\n a\n-X\n+B\n c\n")
    assert change.patch_matches(repo.path, built, g) is False


def test_a_patch_old_line_past_the_end_of_the_built_blob_does_not_match(repo):
    built = repo.commit({"m.py": "a\n"})
    (f,) = change.parse_diff("--- a/m.py\n+++ b/m.py\n@@ -5 +5 @@\n-e\n+E\n")
    assert change.patch_matches(repo.path, built, f) is False


def test_a_patch_to_a_file_the_built_commit_does_not_have_does_not_match_unless_it_adds(repo):
    built = repo.commit({"m.py": "a\n"})
    (f,) = change.parse_diff("--- a/other.py\n+++ b/other.py\n@@ -1 +1 @@\n-a\n+b\n")
    assert change.patch_matches(repo.path, built, f) is False
    (g,) = change.parse_diff("--- /dev/null\n+++ b/n.py\n@@ -0,0 +1 @@\n+a\n")
    assert change.patch_matches(repo.path, built, g) is True


# ------------------------------------------------------------------------------------------------------------------ B6 M-2: a patch that shows no old line cannot vouch for the snapshot

BLOB = "a\nb\nc\nd\ne\n"
INSERT_U0 = "--- a/m.py\n+++ b/m.py\n@@ -3,0 +4 @@\n+X\n"                         # inserts after old line 3, shows no old line
INSERT_U3 = "--- a/m.py\n+++ b/m.py\n@@ -1,5 +1,6 @@\n a\n b\n c\n+X\n d\n e\n"   # the same insertion with its context


def test_an_insert_only_patch_with_no_context_is_unverifiable_even_against_a_blob_that_shares_nothing(repo):
    built = repo.commit({"m.py": "totally\ndifferent\ntext\nhere\nnow\n"})
    (u0,) = change.parse_diff(INSERT_U0)
    assert u0.old_lines == () and u0.inserts == ((3, 1),)
    assert change.patch_matches(repo.path, built, u0) is False                  # was ``all([])``: True


def test_the_same_insertion_with_context_is_checked_against_the_blob(repo):
    built = repo.commit({"m.py": BLOB})
    (u3,) = change.parse_diff(INSERT_U3)
    assert change.patch_matches(repo.path, built, u3) is True
    moved = repo.commit({"m.py": "z\n" + BLOB})                                  # the file moved on: line 1-3 are not a, b, c
    assert change.patch_matches(repo.path, moved, u3) is False


def test_an_insertion_into_an_empty_built_file_is_verifiable(repo):
    built = repo.commit({"m.py": ""})
    (f,) = change.parse_diff("--- a/m.py\n+++ b/m.py\n@@ -0,0 +1 @@\n+X\n")
    assert change.patch_matches(repo.path, built, f) is True
    built2 = repo.commit({"m.py": "not empty\n"})
    assert change.patch_matches(repo.path, built2, f) is False


RENAME_ONLY = "diff --git a/old.py b/new.py\nsimilarity index 100%\nrename from old.py\nrename to new.py\n"


def test_a_pure_rename_entry_is_read_and_matches_when_the_old_path_is_in_the_built_commit(repo):
    built = repo.commit({"old.py": "a\n"})
    (f,) = change.parse_diff(RENAME_ONLY)
    assert (f.old_path, f.new_path, f.removed, f.inserts, f.old_lines) == ("old.py", "new.py", (), (), ())
    assert change.patch_matches(repo.path, built, f) is True
    elsewhere = repo.commit({"x.py": "a\n"}, delete=["old.py"])
    assert change.patch_matches(repo.path, elsewhere, f) is False


def test_the_new_side_line_numbers_of_added_lines_are_kept():
    (f,) = change.parse_diff(DIFF.split("diff --git a/gone.py")[0])
    assert f.added == (4, 5, 12, 13)                                            # new4 and new4b replace old 4; two lines at new 12 and 13
    files = by_path(change.parse_diff(DIFF))
    assert files["fresh.py"].added == (1, 2) and files["gone.py"].added == ()
