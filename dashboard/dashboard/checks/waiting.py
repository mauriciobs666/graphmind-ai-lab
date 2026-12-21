"""Waiting on the owner: (a) paused-unit questions, (b) unplanned requirements, (c) open documents
whose latest review says "needs changes" (plan 3.1, FR-6).

`collect_waiting(graph, repo_root)` reads the coordination graph through a `ReadOnlyGraph` and the
file tree under `repo_root`, and returns `Finding`s in area `waiting`. It raises on any read
failure; D4b's `coordination.py` maps that to an unreadable result and assembles the one check.

This module also owns the text-safety helpers every finding built from file or ledger text goes
through (`strip_controls`, `redact`, `free_text`, `plain`): control and bidi characters are removed
and text is clipped for every field; credential-shaped strings are masked in the free-text fields
only (a question, a status text, a verdict), never in a path, slug, ref or id (FR-12, plan 3.3).
"""

from __future__ import annotations

import os
import re
import stat
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any

from coordgraph.parse.header import header_index, parse_header
from coordgraph.views import Q_PAUSED, Q_REVIEWS, ro

from dashboard.model import DETAIL_CLIP, Finding, clip

SOURCE = "coordination"
REDACTED = "[redacted]"
TITLE_CLIP = 140
PRE_SCAN = 100_000  # characters whose whitespace is collapsed (linear) before the slice below
MAX_SCAN = 4_000  # characters examined before redaction (bounds regex work; output clips to 600)

# --- text safety ---------------------------------------------------------------------------------

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?|\x1b[@-_]")
# What renders as nothing (or as a blank) is removed before redaction and before display, so it can
# neither split a credential past the patterns nor hide text. By rule: Unicode category Cf (format),
# Zl/Zp (line and paragraph separators), the Default_Ignorable_Code_Point set (Hangul fillers,
# variation selectors, tag characters, Khmer inherent vowels, Mongolian selectors, ...), the
# ideographic space and the braille blank. Kept: the Cf characters that draw a visible mark (Arabic
# and Syriac number signs, Brahmi/Kaithi number signs), since stripping them changes what a reader
# sees. Display and redaction share this one view; emoji ZWJ sequences and `U+FE0F` therefore lose
# their joiner and presentation selector (the tracked corpus holds `U+FE0F` only).
_DEFAULT_IGNORABLE = (
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160), (0x17B4, 0x17B5),
    (0x180B, 0x180F), (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F), (0x3164, 0x3164),
    (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF), (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF),
)  # fmt: skip
_BLANKS = (0x2800, 0x3000)
_VISIBLE_CF = frozenset(
    {*range(0x0600, 0x0606), 0x06DD, 0x070F, 0x0890, 0x0891, 0x08E2, 0x110BD, 0x110CD}
)


def _invisible_pattern() -> re.Pattern[str]:
    hidden = {cp for lo, hi in _DEFAULT_IGNORABLE for cp in range(lo, hi + 1)} | set(_BLANKS)
    # Cf, Zl and Zp occur only below U+20000 and in the tag block (covered above)
    hidden |= {
        cp
        for cp in range(0x20000)
        if unicodedata.category(chr(cp)) in ("Cf", "Zl", "Zp") and cp not in _VISIBLE_CF
    }
    ranges: list[list[int]] = []
    for cp in sorted(hidden - _VISIBLE_CF):
        if ranges and cp == ranges[-1][1] + 1:
            ranges[-1][1] = cp
        else:
            ranges.append([cp, cp])
    return re.compile("[" + "".join(f"\\U{lo:08x}-\\U{hi:08x}" for lo, hi in ranges) + "]")


_INVISIBLE = _invisible_pattern()
_CONTROL = re.compile("[\x00-\x1f\x7f-\x9f]")


def strip_controls(text: str) -> str:
    """Remove ANSI sequences, C0/C1 controls and bidi/zero-width characters; one line out."""
    text = _ANSI.sub("", text)
    text = _INVISIBLE.sub("", text)
    return " ".join(_CONTROL.sub(" ", text).split())


_PEM = re.compile(r"-----BEGIN.*?(?:-----END[^-]*-----|\Z)", re.DOTALL)
_TOKEN = re.compile(
    r"\b(?:AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{30,}|xox[abprs]-[A-Za-z0-9-]{10,}|glpat-[A-Za-z0-9_-]{20,})"
)
_RUN = re.compile(r"[A-Za-z0-9+/_=-]{32,}")
_SEPARATORS = re.compile(r"[-_/+=]+")
_WORDLIKE = re.compile(r"[a-z0-9]+|[A-Z0-9]+|[A-Z][a-z0-9]+")
_SEGMENT_MAX = 24


_AWS_SPLIT = re.compile(r"\bAKIA(?:[ ]?[0-9A-Z]){16}\b")
_URL_PASSWORD = re.compile(r"(\b[A-Za-z][A-Za-z0-9+.-]*://[^\s:/@]*:)[^\s@/]+(?=@)")
_BEARER = re.compile(r"(\bBearer[ ]+)([A-Za-z0-9._~+/=-]{4,})", re.IGNORECASE)
_KEY_NAME = r"\b[\w-]{0,40}(?:password|passwd|pwd|api[_-]?key|secret|token)[\"']?[ ]*"
_KEY_VALUE = re.compile(rf"({_KEY_NAME}=[ ]*[\"']?)[^\s\"',;}})]{{4,}}", re.IGNORECASE)
_KEY_COLON = re.compile(rf"({_KEY_NAME}:[ ]*[\"']?)([^\s\"',;}})]{{8,}})", re.IGNORECASE)
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.eyJ[A-Za-z0-9_-]{5,}(?:\.[A-Za-z0-9_-]*)?")
_EMPHASIS = (
    re.compile(r"(?<!\w)\*\*(?=\S)(.+?)(?<=\S)\*\*"),
    re.compile(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)"),
)


def _bearer(m: re.Match[str]) -> str:
    """A bearer value is a token when it has a digit, or is 8+ characters of mixed case or
    separators; a plain lowercase word stays."""
    value = m.group(2)
    structured = any(c in value for c in "._-/+=") or (
        value.lower() != value and value.upper() != value
    )
    if any(c.isdigit() for c in value) or (len(value) >= 8 and structured):
        return m.group(1) + REDACTED
    return m.group()


def _colon_value(m: re.Match[str]) -> str:
    """`key: value` is masked only when the value looks like a secret (letters and digits)."""
    value = m.group(2)
    if any(c.isdigit() for c in value) and any(c.isalpha() for c in value):
        return m.group(1) + REDACTED
    return m.group()


def strip_emphasis(text: str) -> str:
    """Drop markdown emphasis markers (`**x**`, `__x__`, backticks) so the line reads plainly."""
    text = text[:MAX_SCAN]
    for pattern in _EMPHASIS:
        text = pattern.sub(r"\1", text)
    return text.replace("`", "")


def _secret_like(run: str) -> bool:
    """A long run is credential-shaped when it mixes digits and letters and is not made of
    short, plainly worded segments (a slug such as `...-egress-spec3-indexer-security`)."""
    if not (any(c.isdigit() for c in run) and any(c.isalpha() for c in run)):
        return False
    segments = [s for s in _SEPARATORS.split(run) if s]
    return not all(len(s) <= _SEGMENT_MAX and _WORDLIKE.fullmatch(s) for s in segments)


def redact(text: str) -> str:
    """Mask credential-shaped substrings, best effort: a PEM block whole, AKIA/sk-/gh*_/xox* tokens,
    split AWS keys, the password of a `scheme://user:pass@host` URL, a JWT, `Bearer <token>`,
    `key=value` and (secret-looking) `key: value` forms (password, api_key, secret, token; the key
    name stays), and 32-plus-character runs that look random (this includes hex hashes). Only the
    first MAX_SCAN characters are examined. Not for paths."""
    text = _PEM.sub(REDACTED, text[:MAX_SCAN])
    text = _TOKEN.sub(REDACTED, text)
    text = _AWS_SPLIT.sub(REDACTED, text)
    text = _URL_PASSWORD.sub(lambda m: m.group(1) + REDACTED, text)
    text = _JWT.sub(REDACTED, text)
    text = _BEARER.sub(_bearer, text)
    text = _KEY_COLON.sub(_colon_value, text)
    text = _KEY_VALUE.sub(lambda m: m.group(1) + REDACTED, text)
    return _RUN.sub(lambda m: REDACTED if _secret_like(m.group()) else m.group(), text)


def _bounded(text: object) -> str:
    """Controls stripped and whitespace collapsed first (linear, so padding cannot push a secret
    past the cut), then at most MAX_SCAN characters kept for the regex work."""
    return strip_controls(str(text)[:PRE_SCAN])[:MAX_SCAN]


def free_text(text: object, limit: int = DETAIL_CLIP) -> str:
    """Free text from a ledger or review: controls stripped, secrets masked, emphasis markers
    dropped, then clipped."""
    return clip(strip_emphasis(redact(_bounded(text))), limit)


def plain(text: object, limit: int = DETAIL_CLIP) -> str:
    """A path, slug, ref or id: controls stripped and clipped, never redacted."""
    return clip(_bounded(text), limit)


def _title(text: str) -> str:
    return text if len(text) <= TITLE_CLIP else text[: TITLE_CLIP - 1] + "…"


# --- filesystem helpers -------------------------------------------------------------------------

_SUBJECT_DIRS = ("requirements", "plans", "test-plans", "manuals")
_ROLE_SUFFIXES = ("-ml", "-graph", "-rca", "-impl", "-report", "-coordination", "-security")
_CLOSED = frozenset({"archived", "superseded"})
_HEAD_BYTES = 16_384
_PATH_TOKEN = re.compile(r"`([^`\s]+\.md)`")
_REVIEWS_FIELD = re.compile(r"\*\*Reviews:\*\*(.*?)(?=\s·\s\*\*[^:*]+:\*\*|\Z)")
_TICKED = re.compile(r"`([^`]+)`")
_PRUNED_TOP = frozenset({"node_modules"})


def _component_of(path: str) -> str:
    """First path segment; '' for the repo-root `docs/` tree."""
    parts = PurePosixPath(path).parts
    return "" if len(parts) < 2 or parts[0] == "docs" else parts[0]


def _safe_file(root: Path, rel: str) -> Path | None:
    """`root/rel` when it is an existing regular file inside `root`, else None."""
    if not rel or "\x00" in rel or rel.startswith(("/", "\\")):
        return None
    try:
        resolved = (root / rel).resolve()
        if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
            return None
    except OSError:
        return None
    return resolved


def open_regular(path: Path) -> IO[bytes] | None:
    """The file open for reading, only when it is a regular file at the moment of the open.

    `_safe_file` checks and the open follows, so a file swapped for a FIFO in between would block
    forever: the open is non-blocking, refuses a symlink in the last component and checks the
    descriptor itself (`fstat`). None when it is not a regular file or cannot be opened."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            return None
        return os.fdopen(fd, "rb")
    except OSError:
        os.close(fd)
        return None


def _read_head(root: Path, rel: str, limit: int = _HEAD_BYTES) -> str | None:
    path = _safe_file(root, rel)
    if path is None:
        return None
    fh = open_regular(path)
    if fh is None:
        return None
    try:
        with fh:
            return fh.read(limit).decode("utf-8", "replace").removeprefix("\ufeff")
    except OSError:
        return None


def _doc_status(root: Path, rel: str) -> str | None:
    """The `Status:` token of a document's header block (None: no header or unreadable)."""
    text = _read_head(root, rel)
    header = parse_header(text) if text is not None else None
    return header.doc_status if header is not None else None


def _is_open(status: str | None) -> bool:
    return status not in _CLOSED


def _reviews_tokens(text: str) -> list[str]:
    """Backticked paths in a header's `Reviews:` field (several may follow, ` · `-separated)."""
    lines = text.splitlines()
    idx = header_index(lines)
    if idx is None:
        return []
    m = _REVIEWS_FIELD.search(lines[idx])
    return _TICKED.findall(m.group(1)) if m else []


def _docs_dirs(root: Path, kinds: Sequence[str] = _SUBJECT_DIRS) -> list[str]:
    """Repo-relative directories `<c>/docs/<kind>` (and root `docs/<kind>`) that exist, for the
    subject kinds unless `kinds` names others."""
    tops = [""]
    try:
        tops += sorted(
            e.name
            for e in os.scandir(root)
            if e.is_dir(follow_symlinks=False)
            and not e.name.startswith(".")
            and e.name not in _PRUNED_TOP
        )
    except OSError:
        pass
    out = []
    for top in tops:
        for kind in kinds:
            rel = f"{top}/docs/{kind}" if top else f"docs/{kind}"
            if (root / rel).is_dir():
                out.append(rel)
    return out


def _listing(root: Path, rel_dir: str) -> list[str]:
    try:
        return sorted(e.name for e in os.scandir(root / rel_dir) if e.name.endswith(".md"))
    except OSError:
        return []


def reviews_index(root: Path) -> dict[str, list[str]]:
    """`{review path: [documents whose Reviews: header names it]}` over the subject directories.

    A token is also read relative to the citing document's component (`docs/reviews/x.md` in a
    `model-bench/` plan names `model-bench/docs/reviews/x.md`)."""
    index: dict[str, list[str]] = {}
    for rel_dir in _docs_dirs(root):
        for name in _listing(root, rel_dir):
            doc = f"{rel_dir}/{name}"
            text = _read_head(root, doc, 4096)
            if text is None:
                continue
            comp = _component_of(doc)
            for token in _reviews_tokens(text):
                key = token
                if comp and token.startswith("docs/") and _safe_file(root, f"{comp}/{token}"):
                    key = f"{comp}/{token}"  # the component's own review, when it exists
                index.setdefault(key, []).append(doc)
    return index


# --- (c) the subject of a review ---------------------------------------------------------------

STEP_LABELS = {1: "Reviews: header", 2: "slug rule", 3: "cited path"}
NOT_FOUND = "subject not found"


@dataclass(frozen=True)
class Subject:
    step: int | None  # 1 Reviews: header, 2 slug rule, 3 first cited path, None not found
    paths: tuple[str, ...]
    statuses: tuple[str | None, ...]

    @property
    def found(self) -> bool:
        return self.step is not None

    @property
    def open(self) -> bool:
        """Any subject still open counts; none found falls back to the review itself (open).

        A cited path (step 3) is a guess over prose, so it can only keep a review open."""
        if not self.found or self.step == 3:
            return True
        return any(_is_open(s) for s in self.statuses)


def _slug_bases(review_path: str) -> list[str]:
    slug = PurePosixPath(review_path).name.removesuffix(".md")
    stripped = slug
    for suffix in _ROLE_SUFFIXES:
        if stripped.endswith(suffix):
            stripped = stripped[: -len(suffix)]
            break
    stripped = re.sub(r"\d+$", "", stripped)
    bases = []
    for base in (stripped, slug):
        if base and base not in bases:
            bases.append(base)
    return bases


def _own_reviews_field(root: Path, review_path: str, comp: str) -> list[str]:
    text = _read_head(root, review_path, 4096)
    out = []
    for token in _reviews_tokens(text or ""):
        for cand in (token, f"{comp}/{token}" if comp and token.startswith("docs/") else None):
            if cand and cand != review_path and _safe_file(root, cand) is not None:
                out.append(cand)
                break
    return out


def _cited_paths(text: str) -> list[str]:
    """Backticked `docs/<kind>/x.md` or `<component>/docs/<kind>/x.md` paths, subject kinds only
    (a review citing another review is not naming its subject)."""
    out = []
    for token in _PATH_TOKEN.findall(text):
        parts = PurePosixPath(token).parts
        offset = 0 if parts[0] == "docs" else 1 if len(parts) > 1 and parts[1] == "docs" else None
        if offset is not None and len(parts) == offset + 3 and parts[offset + 1] in _SUBJECT_DIRS:
            out.append(token)
    return out


def resolve_subject(
    root: Path, review_path: str, index: Mapping[str, Sequence[str]] | None = None
) -> Subject:
    """The reviewed document(s), first hit wins: (1) a `Reviews:` header (the review's own, or a
    document naming this review), (2) the slug rule over the review's component and the repo root,
    (3) the first backticked `docs/...` path in the review's first 15 lines, (4) none."""
    root = Path(root)
    comp = _component_of(review_path)
    idx = reviews_index(root) if index is None else index

    step1 = _own_reviews_field(root, review_path, comp)
    step1 += [d for d in idx.get(review_path, ()) if d != review_path and d not in step1]
    if step1:
        return _subject(root, 1, step1)

    bases = _slug_bases(review_path)
    wanted = [re.compile(re.escape(b) + r"\d*\.md") for b in bases]
    homes = ["docs"] if not comp else [f"{comp}/docs", "docs"]
    step2: list[str] = []
    for home in homes:
        for kind in _SUBJECT_DIRS:
            rel_dir = f"{home}/{kind}"
            for name in _listing(root, rel_dir):
                if any(w.fullmatch(name) for w in wanted):
                    step2.append(f"{rel_dir}/{name}")
    if step2:
        return _subject(root, 2, step2)

    head = "\n".join((_read_head(root, review_path, 8192) or "").splitlines()[:15])
    for token in _cited_paths(head):
        if token.endswith("-coordination.md"):
            continue  # a ledger is never a reviewed document
        for cand in (token, f"{comp}/{token}" if comp and token.startswith("docs/") else None):
            if cand and cand != review_path and _safe_file(root, cand) is not None:
                return _subject(root, 3, [cand])
    return Subject(None, (), ())


def _subject(root: Path, step: int, paths: Iterable[str]) -> Subject:
    ordered = tuple(dict.fromkeys(paths))
    return Subject(step, ordered, tuple(_doc_status(root, p) for p in ordered))


@dataclass(frozen=True)
class ReviewAssessment:
    row: Mapping[str, Any]
    subject: Subject

    @property
    def counts(self) -> bool:
        return self.subject.open


def assess_reviews(rows: Iterable[Mapping[str, Any]], root: Path) -> list[ReviewAssessment]:
    root = Path(root)
    rows = list(rows)
    index = reviews_index(root) if rows else {}
    return [ReviewAssessment(r, resolve_subject(root, str(r["path"]), index)) for r in rows]


# --- (b) a requirement with no plan -------------------------------------------------------------

Q_READY = """MATCH (q:Requirement) WHERE q.docStatus = 'Ready for design'
RETURN q.component AS component, q.path AS path, q.docStatus AS status, q.syncedAt AS syncedAt
ORDER BY path"""


def has_plan(root: Path, requirement_path: str) -> bool:
    """`<c>/docs/plans/<slug>.md` or the successor-ordinal form `<slug><digits>.md` exists."""
    p = PurePosixPath(requirement_path)
    slug = p.name.removesuffix(".md")
    plans = p.parent.parent / "plans"
    pattern = re.compile(re.escape(slug) + r"\d*\.md")
    return any(pattern.fullmatch(n) for n in _listing(Path(root), plans.as_posix()))


# --- the three kinds ---------------------------------------------------------------------------


def _questions(rows: Iterable[Mapping[str, Any]]) -> list[Finding]:
    out = []
    for r in rows:
        unit = plain(r.get("unit") or r["key"], 120)
        question = r.get("question")
        if question:
            title = f"{unit}: {free_text(question, TITLE_CLIP)}"
        else:
            title = f"{unit}: paused, no question recorded"
        detail = {
            # Stated limit: these paths (here, `requirement` and `review`) are `plain`, not masked;
            # a credential-shaped file name shows whole on page 1 while page 2 and drift mask it.
            "ledger": plain(r["path"]),
            "unit": unit,
            "component": plain(r.get("component") or ""),
            "asked on": plain(r.get("askedOn") or "not recorded"),
            "question": free_text(question) if question else "not recorded",
            "status text": free_text(r.get("statusText") or ""),
        }
        out.append(
            Finding.create(
                area="waiting",
                kind="question",
                key=str(r["key"]),
                title=_title(title),
                source=SOURCE,
                detail=detail,
            )
        )
    return out


def _unplanned(rows: Iterable[Mapping[str, Any]], root: Path) -> list[Finding]:
    out = []
    for r in rows:
        path = str(r["path"])
        if has_plan(root, path):
            continue
        slug = PurePosixPath(path).name.removesuffix(".md")
        plans = PurePosixPath(path).parent.parent / "plans" / f"{slug}.md"
        out.append(
            Finding.create(
                area="waiting",
                kind="unplanned-requirement",
                key=path,
                title=_title(f"{plain(path, 120)}: Ready for design, no plan"),
                source=SOURCE,
                detail={
                    "requirement": plain(path),
                    "status": plain(r.get("status") or ""),
                    "expected plan": plain(plans.as_posix()),
                    "component": plain(r.get("component") or ""),
                },
            )
        )
    return out


def _needs_changes(assessments: Iterable[ReviewAssessment]) -> list[Finding]:
    out = []
    for a in assessments:
        if not a.counts:
            continue
        row, subject = a.row, a.subject
        path = str(row["path"])
        out.append(
            Finding.create(
                area="waiting",
                kind="needs-changes",
                key=path,
                title=_title(f"{plain(path, 120)}: needs changes"),
                source=SOURCE,
                detail={
                    "review": plain(path),
                    "component": plain(row.get("component") or ""),
                    "pass": plain(row.get("pass") if row.get("pass") is not None else ""),
                    "verdict": free_text(row.get("verdict") or ""),
                    "subject": ", ".join(plain(p) for p in subject.paths) or NOT_FOUND,
                    "subject status": ", ".join(s or "no header" for s in subject.statuses)
                    or "unknown",
                    "found by": STEP_LABELS.get(subject.step, NOT_FOUND)
                    if subject.found
                    else NOT_FOUND,
                },
            )
        )
    return out


def collect_waiting(graph: Any, repo_root: Path | str) -> list[Finding]:
    """Waiting (a), (b), (c) findings; raises if the graph cannot be read."""
    root = Path(repo_root)
    paused = ro(graph, Q_PAUSED)
    ready = ro(graph, Q_READY)
    reviews = ro(graph, Q_REVIEWS)
    return [
        *_questions(paused),
        *_unplanned(ready, root),
        *_needs_changes(assess_reviews(reviews, root)),
    ]
