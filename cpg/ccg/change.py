"""The change input of the connected code graph (P3 B1, ``docs/plans/connected-code-graph-p3.md`` §3.2): a diff, a patch, a commit range or a branch,
read as the *old-side* lines it changes, and the two checks that the snapshot is what the change is a change of.

Read-only: every git call goes through ``ccg.gitsafe`` (no write subcommand exists there; the patch-to-commit write path is ``ccg.gitscratch``, B3a, not used
here). A repository and a patch are untrusted text: paths are checked (relative, no ``..``, no NUL), sizes are capped, a malformed diff is a
:class:`ChangeError`, never a guess.

``parse_diff`` reads unified-diff text (``git diff``/``git format-patch`` output, or a plain ``diff -u``); ``range_changes`` runs ``git diff`` between two commits
and parses it, with ``--no-renames`` (a rename is the old path deleted and the new path added) and fixed ``a/``/``b/`` prefixes (a repository's ``diff.noprefix``
must not change what is read). A :class:`FileChange` holds only the old side: the removed lines, where text was inserted (after which old line, how many) and
the old lines the diff shows (context and removed) so that a patch can be held against the built blob.

``unit_matches`` and ``patch_matches`` are the snapshot-match rule: a unit matches a base commit when its tree at the base equals its tree at the commit it was
built from (a commit that does not touch the unit changes nothing); a patch matches when its old-side lines are the built blob's.
"""
from __future__ import annotations

import posixpath
import re
import subprocess
from dataclasses import dataclass

from ccg import gitsafe

MAX_DIFF_BYTES = 16 * 1024 * 1024
MAX_FILES = 5000
MAX_PATH_BYTES = 4096
_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_REV_OK = re.compile(r"\A[^\x00-\x20\x7f~^:?*\[\\][^\x00\x7f]*\Z")        # no control characters; a leading ``-`` is refused below
_SHA = re.compile(r"\A[0-9a-f]{40}([0-9a-f]{24})?\Z")


class ChangeError(ValueError):
    """The change input is unusable: bad diff text, a revision git does not know, histories without a common ancestor. Value-free enough to show."""


@dataclass(frozen=True)
class FileChange:
    """One file of a diff, old side only. ``removed``: old line numbers removed or replaced (sorted). ``inserts``: ``(after old line, count)``, ``0`` = before line 1.
    ``old_lines``: ``(old line number, text)`` of every old line the diff shows. ``added``: the *new*-side line numbers of the lines the diff adds (what a preview, which holds the
    head side, maps). ``whole``: every line of ``old_path`` counts as changed (built by the head-side mapping of a renamed file, never by the parsers)."""
    old_path: str | None
    new_path: str | None
    removed: tuple[int, ...] = ()
    inserts: tuple[tuple[int, int], ...] = ()
    old_lines: tuple[tuple[int, str], ...] = ()
    binary: bool = False
    added: tuple[int, ...] = ()
    whole: bool = False

    @property
    def renamed_only(self) -> bool:
        """A path moved with no line changed (``rename from``/``rename to`` and nothing else)."""
        return (self.old_path is not None and self.new_path is not None and self.old_path != self.new_path
                and not (self.removed or self.inserts or self.added or self.binary))

    @property
    def status(self) -> str:
        return "added" if self.old_path is None else "deleted" if self.new_path is None else "modified"

    @property
    def path(self) -> str:
        return self.old_path or self.new_path or ""


# ------------------------------------------------------------------------------------------------------------------ parsing

_ESC = {"n": "\n", "t": "\t", "\\": "\\", '"': '"', "a": "\a", "b": "\b", "f": "\f", "r": "\r", "v": "\v"}


def _unquote(text: str) -> str:
    """git's C-style quoting of a path (``"a/s\\303\\274.py"``)."""
    body, out, i = text[1:-1], bytearray(), 0
    while i < len(body):
        c = body[i]
        if c != "\\":
            out += c.encode("utf-8", "surrogateescape")
            i += 1
        elif i + 1 < len(body) and body[i + 1] in _ESC:
            out += _ESC[body[i + 1]].encode()
            i += 2
        elif re.fullmatch(r"[0-3][0-7]{2}", body[i + 1:i + 4]):
            out.append(int(body[i + 1:i + 4], 8))
            i += 4
        else:
            raise ChangeError("a quoted path of the diff is malformed")
    return out.decode("utf-8", "surrogateescape")


def _path(raw: str, *, prefixed: bool = True) -> str | None:
    """A path of a ``---``/``+++``/``diff --git`` line: unquoted, without a timestamp and the ``a/``/``b/`` prefix; ``None`` for ``/dev/null``. Checked."""
    raw = raw.rstrip("\r")
    if raw.startswith('"'):
        end = raw.rfind('"')
        if end < 1:
            raise ChangeError("a quoted path of the diff is malformed")
        raw = _unquote(raw[:end + 1])
    else:
        raw = raw.split("\t", 1)[0]
    if raw == "/dev/null":
        return None
    if prefixed:
        if raw[:2] not in ("a/", "b/"):
            raise ChangeError("a path of the diff has no a/ or b/ prefix")
        raw = raw[2:]
    if not raw or "\0" in raw or raw.startswith("/") or len(raw.encode("utf-8", "surrogateescape")) > MAX_PATH_BYTES:
        raise ChangeError("a path of the diff is unusable")
    if any(part in ("..", "") for part in raw.split("/")) or posixpath.normpath(raw) != raw:
        raise ChangeError("a path of the diff leaves the repository or is not normalized")
    return raw


class _File:
    def __init__(self) -> None:
        self.old: str | None = None
        self.new: str | None = None
        self.seen_old = self.seen_new = self.binary = False
        self.removed: list[int] = []
        self.inserts: dict[int, int] = {}
        self.old_lines: dict[int, str] = {}
        self.added: list[int] = []

    def freeze(self) -> FileChange:
        return FileChange(self.old, self.new, tuple(sorted(set(self.removed))), tuple(sorted(self.inserts.items())), tuple(sorted(self.old_lines.items())), self.binary,
                          tuple(sorted(set(self.added))))


def _git_header(line: str, f: _File) -> None:
    """``diff --git a/X b/Y``: the paths when the line is unambiguous (a quoted first path, or two equal halves); otherwise the ``---``/``+++`` or rename lines decide."""
    rest = line[len("diff --git "):]
    if rest.startswith('"'):
        end = rest.find('" ', 1)
        if end > 0:
            f.old, f.new = _path(rest[:end + 1]), _path(rest[end + 2:])
        return
    if len(rest) % 2 == 1:
        half = len(rest) // 2
        left, right = rest[:half], rest[half + 1:]
        if rest[half] == " " and left.startswith("a/") and right.startswith("b/") and left[2:] == right[2:] and not right.startswith('"'):
            f.old, f.new = _path(left), _path(right)


_EXTENDED = ("old mode", "new mode", "index ", "similarity index", "dissimilarity index", "copy from", "copy to", "new file mode", "deleted file mode")


def parse_diff(text: str | bytes) -> list[FileChange]:
    """The files of a unified diff, old side only. :class:`ChangeError` for anything that is not one."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "surrogateescape")
    if not isinstance(text, str) or len(text) > MAX_DIFF_BYTES:
        raise ChangeError(f"a diff is text of at most {MAX_DIFF_BYTES} bytes")
    if "\0" in text:
        raise ChangeError("a diff holds no NUL")
    files: list[FileChange] = []
    cur: _File | None = None
    seen_git = False
    in_binary = False
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    def close() -> None:
        nonlocal cur
        if cur is not None:
            if cur.old is None and cur.new is None and not (cur.seen_old and cur.seen_new):
                raise ChangeError("a file of the diff names no path")
            files.append(cur.freeze())
            if len(files) > MAX_FILES:
                raise ChangeError(f"a diff holds at most {MAX_FILES} files")
        cur = None

    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            close()
            cur, seen_git, in_binary = _File(), True, False
            _git_header(line, cur)
        elif in_binary:
            pass
        elif line == "-- " and cur is not None:                    # the signature of a format-patch mail
            break
        elif line.startswith(("Binary files ", "GIT binary patch")):
            if cur is None:
                raise ChangeError("the diff is not a unified diff")
            cur.binary, in_binary = True, line.startswith("GIT binary patch")
        elif line.startswith("--- ") and (cur is None or not cur.seen_old or not seen_git):
            if cur is None or cur.seen_old:
                close()
                cur = _File()
            cur.old, cur.seen_old = _path(line[4:]), True
        elif line.startswith("+++ ") and cur is not None and cur.seen_old and not cur.seen_new:
            cur.new, cur.seen_new = _path(line[4:]), True
        elif line.startswith("@@"):
            if cur is None or not (cur.seen_old and cur.seen_new):
                raise ChangeError("a hunk comes before its file header")
            m = _HUNK.match(line)
            if not m:
                raise ChangeError("a hunk header is malformed")
            old_start, old_n = int(m[1]), int(m[2]) if m[2] is not None else 1
            new_n = int(m[4]) if m[4] is not None else 1
            if old_n == 0:
                old_start += 1                                     # an insertion after line N is written ``-N,0``: the next old line is N+1
            i = _hunk(lines, i + 1, cur, old_start, old_n, new_n, int(m[3]))
            continue
        elif cur is not None and not cur.seen_old and line.startswith("rename from "):
            cur.old = _path(line[len("rename from "):], prefixed=False)
        elif cur is not None and not cur.seen_old and line.startswith("rename to "):
            cur.new = _path(line[len("rename to "):], prefixed=False)
        elif cur is not None and not cur.seen_old and line.startswith(_EXTENDED):
            pass
        elif line.startswith("\\ ") or not line.strip():
            pass
        elif cur is not None:
            raise ChangeError("the diff holds text that is not a unified diff")
        i += 1
    close()
    if not files:
        raise ChangeError("the text holds no file of a unified diff")
    return files


def _hunk(lines: list[str], i: int, f: _File, old_line: int, old_n: int, new_n: int, new_line: int) -> int:
    """Consume one hunk's body from ``lines[i]`` (its ``old_n`` old and ``new_n`` new lines, the new side starting at ``new_line``); return the index after it."""
    while old_n > 0 or new_n > 0:
        if i >= len(lines):
            raise ChangeError("a hunk ends before its line counts say")
        line = lines[i]
        tag, body = line[:1], line[1:]
        if tag == "\\":
            i += 1
            continue
        if tag == "" and line == "":                               # a context line that lost its leading space
            tag, body = " ", ""
        if tag == " " and old_n > 0 and new_n > 0:
            f.old_lines[old_line] = body
            old_line, old_n, new_n, new_line = old_line + 1, old_n - 1, new_n - 1, new_line + 1
        elif tag == "-" and old_n > 0:
            f.old_lines[old_line] = body
            f.removed.append(old_line)
            old_line, old_n = old_line + 1, old_n - 1
        elif tag == "+" and new_n > 0:
            after = old_line - 1
            f.inserts[after] = f.inserts.get(after, 0) + 1
            f.added.append(new_line)
            new_n, new_line = new_n - 1, new_line + 1
        else:
            raise ChangeError("a hunk line does not fit its header")
        i += 1
    while i < len(lines) and lines[i].startswith("\\"):
        i += 1
    return i


# ------------------------------------------------------------------------------------------------------------------ git (read-only, through gitsafe)

def _run(repo, *args: str, paths=()) -> bytes:
    try:
        return gitsafe.git(repo, *args, paths=paths, max_output=MAX_DIFF_BYTES)
    except subprocess.CalledProcessError as exc:
        raise ChangeError("git could not answer that revision or range") from exc
    except gitsafe.GitError as exc:
        raise ChangeError(f"the repository cannot be read ({type(exc).__name__})") from exc


def resolve_commit(repo, rev: str) -> str:
    """The commit id of ``rev`` (a sha, a branch, a tag, ``HEAD~2``). A leading ``-``, a control character or an unknown name is a :class:`ChangeError`."""
    if not isinstance(rev, str) or not rev or rev.startswith("-") or not _REV_OK.match(rev) or len(rev) > 256:
        raise ChangeError("a revision is a commit id or a ref name")
    sha = _run(repo, "rev-parse", "--verify", "--end-of-options", f"{rev}^{{commit}}").decode().strip()
    if not _SHA.match(sha):
        raise ChangeError("git returned no commit id")
    return sha


def merge_base(repo, a: str, b: str) -> str:
    """The best common ancestor of two revisions (a branch's base is its merge base with the trunk)."""
    x, y = resolve_commit(repo, a), resolve_commit(repo, b)
    try:
        out = gitsafe.git(repo, "merge-base", x, y, max_output=4096).decode().strip()
    except subprocess.CalledProcessError:
        raise ChangeError("the two revisions have no common ancestor") from None
    except gitsafe.GitError as exc:
        raise ChangeError(f"the repository cannot be read ({type(exc).__name__})") from exc
    if not _SHA.match(out):
        raise ChangeError("the two revisions have no common ancestor")
    return out


def range_changes(repo, base: str, head: str) -> list[FileChange]:
    """The files that differ between two commits, old side only (empty when they are the same tree)."""
    x, y = resolve_commit(repo, base), resolve_commit(repo, head)
    text = _run(repo, "diff", "--no-renames", "--no-color", "-U0", "--src-prefix=a/", "--dst-prefix=b/", x, y)
    return parse_diff(text) if text.strip() else []


def _tree(repo, commit: str, root: str) -> str | None:
    rev = f"{commit}^{{tree}}" if root == "." else f"{commit}:{root}"
    try:
        out = gitsafe.git(repo, "rev-parse", "--verify", "--end-of-options", rev, max_output=4096).decode().strip()
    except (subprocess.CalledProcessError, gitsafe.GitError):
        return None
    return out if _SHA.match(out) else None


def unit_matches(repo, base: str, built_commit: str, root: str) -> bool:
    """The unit at ``root`` is what was built: its tree at ``base`` equals its tree at ``built_commit`` (a missing tree on either side is a mismatch)."""
    if not isinstance(built_commit, str) or not _SHA.match(built_commit) or not isinstance(root, str) or "\0" in root:
        return False
    want, have = _tree(repo, built_commit, root), _tree(repo, base, root)
    return want is not None and want == have


def patch_matches(repo, built_commit: str, f: FileChange) -> bool:
    """The old side of ``f`` is the built blob's: every old line the diff shows (context and removed) is the line at that number. A file the patch adds matches.

    A change that shows no old line vouches for nothing: an insertion with no context (``-U0``) matches only an empty built file (an insertion position is a line number into
    a file that may have moved), and a pure rename (no line of the entry) matches when the old path is in the built commit."""
    if f.old_path is None:
        return True
    if not isinstance(built_commit, str) or not _SHA.match(built_commit):
        return False
    try:
        blob = gitsafe.git(repo, "cat-file", "blob", f"{built_commit}:{f.old_path}", max_output=MAX_DIFF_BYTES)
    except (subprocess.CalledProcessError, gitsafe.GitError):
        return False
    if not f.old_lines:
        return not blob if f.inserts else True
    have = blob.decode("utf-8", "surrogateescape").split("\n")
    return all(0 < n <= len(have) and have[n - 1].rstrip("\r") == text.rstrip("\r") for n, text in f.old_lines)
