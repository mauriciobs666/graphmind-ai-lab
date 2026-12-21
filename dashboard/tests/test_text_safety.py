"""Control-character stripping and credential redaction (plan 3.3, FR-12, AC-10)."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from dashboard.checks.waiting import (
    REDACTED,
    free_text,
    plain,
    redact,
    strip_controls,
    strip_emphasis,
)

REPO = Path(__file__).resolve().parents[2]
LONG_REVIEW_PATH = "docs/reviews/connected-code-graph-egress-spec3-indexer-security.md"
LONG_SLUG = (
    "connected-code-graph-egress-spec3-indexer-security-review"  # 50+ chars, lowercase words
)

AKIA = "AKIA" + "ABCDEFGH12345678"
SK = "sk-" + "Ab3dEf6hIj9kLm2nOp5qRs8tUv1wXy4z"
MIXED40 = "Zq8Rt2KmL5wPx9YhN4cVb7Dg3Fj6Sa1TeUo0Ixy1"
HEX64 = "b63891cf" * 8
GIT_SHA = "217ff7f6" + "0123456789abcdef0123456789ab"[:32]
PEM = (
    "-----BEGIN RSA PRIVATE KEY-----\n"
    "MIIEowIBAAKCAQEA+/+/+/+/+/+/+/+/+/+/+/+/+/+/+/+/+/+/+/+/+/+/+/+/+/+/\n"
    "a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/q/r/s/t/u/v/w/x/y/z/A/B/C/D/E/F/G/H/\n"
    "+Qw9/Zx8/Yv7/Xu6/Wt5/Vs4/Ur3/Tq2/Sp1/Ro0/Qn9/Pm8/Ol7/Nk6/Mj5/Li4/Kh3/\n"
    "-----END RSA PRIVATE KEY-----"
)
SECRETS = [AKIA, SK, MIXED40, HEX64, "MIIEowIBAAKCAQEA", "a/b/c/d/e/f/g/h", "Ur3/Tq2/Sp1"]


# --- control characters -----------------------------------------------------------------------


def test_ansi_sequences_are_removed_whole_not_just_the_escape_byte():
    assert strip_controls("\x1b[31mred\x1b[0m ok") == "red ok"
    assert strip_controls("a\x1b]0;window title\x07b") == "ab"


def test_c0_c1_controls_and_newlines_become_one_line():
    assert strip_controls("a\x00b\x07c\x7fd\x85e\nf\tg\r\nh") == "a b c d e f g h"


def test_bidi_overrides_and_zero_width_characters_are_removed():
    text = "safe\u202eevil\u202c \u2066x\u2069 a\u200bb\ufeffc\u061cd"
    assert strip_controls(text) == "safeevil x abcd"


def test_free_text_and_plain_both_strip_and_clip_at_600():
    assert free_text("x\u202ey") == "xy"
    assert plain("x\u202ey") == "xy"
    assert len(free_text("w " * 1000)) == 600
    assert len(plain("w " * 1000)) == 600


# --- redaction: planted secrets are caught ------------------------------------------------------


@pytest.mark.parametrize("secret", [AKIA, SK, MIXED40, HEX64, GIT_SHA])
def test_each_credential_shape_is_masked_inside_a_sentence(secret):
    out = redact(f"the key is {secret} please rotate")
    assert secret not in out
    assert REDACTED in out
    assert out.startswith("the key is ") and out.endswith(" please rotate")


def test_a_pem_block_is_masked_whole_including_slash_dense_body_lines():
    flat = strip_controls(f"before {PEM} after")
    out = redact(flat)
    assert out == f"before {REDACTED} after"


def test_an_unterminated_pem_block_is_masked_to_the_end_of_the_text():
    flat = strip_controls("note -----BEGIN PRIVATE KEY----- MIIEvQIBADANBgkqhkiG9w0BAQEFAASC/+/")
    assert redact(flat) == f"note {REDACTED}"


def test_secrets_are_caught_after_controls_are_used_to_split_them():
    # an escape sequence inside the token must not defeat the filter
    split = AKIA[:8] + "\x1b[0m" + AKIA[8:]
    out = free_text(f"key {split}")
    assert AKIA not in out and REDACTED in out


# --- redaction: identifiers survive ------------------------------------------------------------


def test_a_long_review_path_and_a_long_slug_inside_a_question_survive():
    text = f"Please decide on {LONG_REVIEW_PATH}; the slug is {LONG_SLUG}."
    assert redact(text) == text
    assert free_text(text) == text


def test_ordinary_long_words_and_snake_case_survive():
    text = "see test_state_coupled_predicate_returns_exactly_the_20_tests and 2026-12-19T10"
    assert redact(text) == text


def test_free_text_secrets_next_to_a_path_mask_only_the_secret():
    out = free_text(f"{LONG_REVIEW_PATH} leaked {MIXED40} here")
    assert LONG_REVIEW_PATH in out and MIXED40 not in out


def test_a_bare_length_rule_is_not_what_decides():
    only_letters = "-".join(["alpha"] * 10)  # 59 characters, no digit
    assert redact(only_letters) == only_letters
    assert redact(f"x {MIXED40}") != f"x {MIXED40}"


# --- redaction: only free text, never an identifier --------------------------------------------


def test_plain_never_masks_even_a_secret_shaped_path():
    path = f"docs/reviews/x-{HEX64[:40]}.md"
    assert plain(path) == path
    assert redact(path) != path  # the same text IS masked when it is free text


# --- corpus: every real review and requirement path -------------------------------------------


def _real_paths() -> list[str]:
    out = []
    for dirpath, dirnames, filenames in os.walk(REPO):
        dirnames[:] = [
            d
            for d in dirnames
            if not d.startswith(".") and d not in {"node_modules", "__pycache__"}
        ]
        rel = Path(dirpath).relative_to(REPO).as_posix()
        if rel.endswith("docs/reviews") or rel.endswith("docs/requirements"):
            out += [f"{rel}/{n}" for n in filenames if n.endswith(".md")]
    return sorted(out)


def test_real_review_and_requirement_paths_have_zero_redaction_hits():
    paths = _real_paths()
    # independent expectations, computed by simple regexes over the file list, not by `redact`
    long_runs = [p for p in paths if re.search(r"[A-Za-z0-9_-]{32,}", p)]
    secret_shaped = [
        p for p in paths if re.search(r"AKIA[0-9A-Z]{16}|\bsk-|BEGIN|[0-9a-f]{32,}", p)
    ]
    assert len(paths) >= 300, "the corpus must be the real tree"
    assert len(long_runs) >= 50, "a bare length rule would hit these: the corpus must contain them"
    expected_hits = len(secret_shaped)
    assert expected_hits == 0

    hits = [p for p in paths if redact(p) != p]
    assert len(hits) == expected_hits, hits
    # and inside a sentence, where the long run touches ordinary words
    in_text = [p for p in paths if free_text(f"see {p} for details") != f"see {p} for details"]
    assert in_text == []


# --- credential shapes beyond the token prefixes; emphasis markers ------------------------------

MASK_CASES = [
    (
        "db at postgres://app:hunter22@db.local:5432/x",
        "db at postgres://app:[redacted]@db.local:5432/x",
    ),
    ("sent Bearer abc123 to it", "sent Bearer [redacted] to it"),
    ("header bearer eyJhbGciOi.payload.sig", "header bearer [redacted]"),
    ("PASSWORD=hunter22 ok", "PASSWORD=[redacted] ok"),
    ("export Api_Key=abcd1234,next", "export Api_Key=[redacted],next"),
    ("db_secret = 'p4ss'", "db_secret = '[redacted]'"),
    ('{"token"=abcd}', '{"token"=[redacted]}'),
    ("key AKIA ABCD EFGH 1234 5678 end", "key [redacted] end"),
    ("key AKIAABCD EFGH12345678 end", "key [redacted] end"),
]


@pytest.mark.parametrize(("raw", "masked"), MASK_CASES)
def test_credential_shapes_are_masked_keeping_the_key_name(raw, masked):
    assert redact(raw) == masked
    assert free_text(raw) == masked


PLAIN_CASES = [
    "docs/plans/token-budget.md",
    "see `docs/plans/password-reset.md` and docs/plans/api-key-rotation-secret.md",
    "the bearer of the token budget is the owner",
    "Bearer authentication is out of scope",
    "token=ab and password=x are too short",
    "Bearer ab and bearer okay",
    "https://example.com/a/b and git@host:repo user:name",
    "AKIA is a prefix, AKIA short",
]


@pytest.mark.parametrize("text", PLAIN_CASES)
def test_paths_slugs_and_prose_that_name_credentials_stay_unchanged(text):
    assert redact(text) == text


def test_plain_fields_never_redact_the_new_shapes():
    for text in ("docs/plans/token=abcd1234.md", "password=hunter22"):
        assert plain(text) == text


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ("**paused** waiting on the owner", "paused waiting on the owner"),
        ("status __paused__ now", "status paused now"),
        ("run `make test` first", "run make test first"),
        ("2 * 3 ** 4 and snake_case_name", "2 * 3 ** 4 and snake_case_name"),
        ("a ** b ** c", "a ** b ** c"),
    ],
)
def test_free_text_drops_emphasis_markers_only(raw, shown):
    assert free_text(raw) == shown
    assert "**paused**" not in free_text("**paused**")


# --- worst-case timing: every regex in the redaction path, adversarial input ---------------------

_B64 = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo0NTY3ODkw"
_KEYWORDS = ("password", "passwd", "pwd", "api_key", "secret", "token", "Bearer ", "AKIA", "eyJ")
_ADVERSARIAL = {
    "hyphen-a": lambda n: "a-" * n,
    "hyphen-ab": lambda n: "ab-" * n,
    "hex": lambda n: "b63891cf" * n,
    "base64": lambda n: _B64 * n,
    "underscore": lambda n: "a_" * n,
    "equals": lambda n: "=" * n,
    "begin": lambda n: "-----BEGIN " * n,
    "scheme": lambda n: "a://" * n,
    "scheme-colon": lambda n: "a://b:" * n,
    "spaces": lambda n: "AKIA " * n,
    "jwt": lambda n: "eyJ" + "a" * n + ".eyJ",
    "ansi": lambda n: "\x1b[" * n,
    "bold": lambda n: "**a " * n,
    **{f"near-{k}": (lambda n, k=k: (k + "-") * n) for k in _KEYWORDS},
    **{f"run-{k}": (lambda n, k=k: "a-" * n + k) for k in _KEYWORDS},
    **{f"eq-{k}": (lambda n, k=k: (k + "=") * n) for k in _KEYWORDS},
    **{f"colon-{k}": (lambda n, k=k: (k + ": ") * n) for k in _KEYWORDS},
}


_ADVERSARIAL.update(
    {
        "url-host": lambda n: "a://" + "b" * n,
        "url-userinfo": lambda n: "a://" + "b:" * n,
        "url-many": lambda n: "x://u:" * n,
        "bold-open": lambda n: "**a " * n,
        "under-open": lambda n: "__a " * n,
        "ticks": lambda n: "`a" * n,
    }
)
TIME_LIMIT_S = 0.2
HARD_LIMIT_S = 3.0


def _timed(fn, text, out) -> None:
    import time

    started = time.monotonic()
    fn(text)
    out.put(time.monotonic() - started)


def _elapsed_or_none(fn, text) -> float | None:
    """Run `fn(text)` in a forked child with a hard deadline: a regex holds the GIL, so only
    another process can fail the test instead of hanging it. None means the deadline passed."""
    import multiprocessing

    ctx = multiprocessing.get_context("fork")
    out = ctx.Queue()
    child = ctx.Process(target=_timed, args=(fn, text, out), daemon=True)
    child.start()
    child.join(HARD_LIMIT_S)
    if child.is_alive():
        child.kill()
        child.join()
        return None
    return out.get(timeout=2)


# fork() from a threaded test process warns on Python 3.12; the child only runs one pure function
# (no locks shared), and nothing else can fail it on a deadline: accept the warning here.
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
@pytest.mark.parametrize("name", sorted(_ADVERSARIAL))
@pytest.mark.parametrize("size", [20_000, 200_000])
def test_worst_case_input_never_holds_the_interpreter_for_long(name, size):
    text = _ADVERSARIAL[name](size // max(1, len(_ADVERSARIAL[name](1))))
    for fn in (free_text, redact, strip_emphasis):
        elapsed = _elapsed_or_none(fn, text)
        assert elapsed is not None, f"{fn.__name__} on {name} x{size} ran past {HARD_LIMIT_S} s"
        assert elapsed < TIME_LIMIT_S, f"{fn.__name__} on {name} x{size}: {elapsed:.2f} s"


@pytest.mark.parametrize(
    "secret",
    [
        AKIA,
        "b63891cf" * 5,
        JWT_FOR_STRADDLE
        := "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r",
    ],
)
def test_padding_cannot_push_a_secret_past_the_cut(secret):
    for pad in (" " * 3_990, "\n" * 3_990, "\t \n" * 2_000):
        masked = free_text(pad + secret, limit=10_000)
        assert secret[:10] not in masked, pad[:2]
        assert REDACTED in masked


JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r"


def test_a_jwt_is_masked_whole():
    assert redact(f"token {JWT} end") == f"token {REDACTED} end"
    assert redact("eyJhbGciOi is not a pair") == "eyJhbGciOi is not a pair"


def test_a_colon_value_is_masked_only_when_it_looks_secret():
    assert redact("password: hunter22abc") == "password: [redacted]"
    assert redact("api_key: 'Ab3dEf6h'") == "api_key: '[redacted]'"
    for plain_text in (
        "token: budget",
        "secret: see the plan",
        "docs/plans/token-budget.md: ready",
        "password: hunter",
        "secret: documentation",
    ):
        assert redact(plain_text) == plain_text


def test_only_the_first_4000_characters_are_examined_by_free_text():
    text = "x" * 6_000
    assert len(free_text(text, limit=10**7)) == 4_000


def test_a_keyword_preceded_by_41_word_characters_is_not_masked_and_40_is():
    """An unbroken run: a hyphen starts a new word boundary, so only `\\w` runs reach the limit."""
    forty, forty_one = "a" * 40, "a" * 41
    assert redact(forty_one + "password=hunterpw") == forty_one + "password=hunterpw"
    assert redact(forty + "password=hunterpw") == forty + "password=" + REDACTED


def test_short_or_one_class_colon_values_are_not_masked():
    for text in ("password: 12345678", "password: Abcdefgh", "password: ab1"):
        assert redact(text) == text


def test_a_soft_hyphen_is_removed_and_cannot_split_a_credential():
    from dashboard.checks.waiting import free_text

    assert free_text("pass\u00adword") == "password"
    assert "sk-" not in free_text("key sk-abcdefgh\u00adijklmnopqrstuvwxyz0123")


# --- security pass m1/m2: more invisible splitters, more credential shapes -----------------------

GHP = "ghp_" + "abcdefghijklmnopqrstuvwxyz0123456789"
AKIA_KEY = "AKIAABCDEFGHIJKLMNOP"
SPLITTERS = [
    "\U000e0041",  # a tag character
    "\U000e0000",
    "\U000e007f",
    "\ufe0f",
    "\ufe00",
    "\u034f",
    "\u180e",
    "\u3164",
    "\u2800",
    "\u2028",
    "\u2029",
    "\u3000",
]


@pytest.mark.parametrize("ch", SPLITTERS, ids=lambda c: f"U+{ord(c):04X}")
@pytest.mark.parametrize("key", [GHP, AKIA_KEY, "sk-" + "A1b2C3d4E5f6G7h8I9j0K1l2"])
def test_an_invisible_character_inside_a_credential_cannot_hide_it(ch, key):
    mid = len(key) // 2
    out = free_text(f"key {key[:mid]}{ch}{key[mid:]} end")
    assert out == "key [redacted] end"


@pytest.mark.parametrize("ch", SPLITTERS, ids=lambda c: f"U+{ord(c):04X}")
def test_an_invisible_character_is_removed_from_free_text(ch):
    assert free_text(f"a{ch}b") == "ab"


def test_the_earlier_invisible_characters_are_still_stripped():
    assert free_text("a\u00ad\u200b\u202e\u2060\ufeff\u061cb") == "ab"


@pytest.mark.parametrize(
    ("raw", "masked"),
    [
        ("cache redis://:pw1secret@host:6379/0 up", "cache redis://:[redacted]@host:6379/0 up"),
        ("pg postgres://u:pw@h/db", "pg postgres://u:[redacted]@h/db"),
        ("tok glpat-abcdefghij0123456789 end", "tok [redacted] end"),
        ("tok glpat-ab_cd-efghij0123456789xyz end", "tok [redacted] end"),
    ],
)
def test_empty_user_url_passwords_and_gitlab_tokens_are_masked(raw, masked):
    assert redact(raw) == masked
    assert free_text(raw) == masked


@pytest.mark.parametrize("text", ["see glpat-short and glpat", "http://host:8300/x and a://b"])
def test_the_new_shapes_leave_ordinary_text_alone(text):
    assert redact(text) == text


# --- security pass 2, R2: the invisible class by rule (Cf + default-ignorable + line separators) --

import unicodedata  # noqa: E402

# Written out here independently of the code: Unicode 15 Default_Ignorable_Code_Point, plus the
# separators and blanks the earlier pass listed.
_DEFAULT_IGNORABLE = [
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160), (0x17B4, 0x17B5),
    (0x180B, 0x180F), (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F), (0x3164, 0x3164),
    (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF), (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF),
]  # fmt: skip
_EXTRA = [0x2028, 0x2029, 0x2800, 0x3000]
# Cf characters that render as visible marks (Arabic/Syriac number signs, Kaithi/Brahmi number
# joiners): kept, because stripping them changes the text a reader sees.
_VISIBLE_CF = [(0x0600, 0x0605), (0x06DD, 0x06DD), (0x070F, 0x070F), (0x0890, 0x0891),
               (0x08E2, 0x08E2), (0x110BD, 0x110BD), (0x110CD, 0x110CD)]  # fmt: skip


def _in(cp, ranges):
    return any(lo <= cp <= hi for lo, hi in ranges)


def _is_hidden(cp):
    if _in(cp, _VISIBLE_CF):
        return False
    return (
        unicodedata.category(chr(cp)) in ("Cf", "Zl", "Zp")
        or _in(cp, _DEFAULT_IGNORABLE)
        or cp in _EXTRA
    )


_EDGE_EXTRAS = {0x1D173, 0x1D17A, 0x13430, 0x13440, 0xE01EF, 0xE0100, 0x206A, 0x206F}
_RANGE_EDGES = {e for lo, hi in _DEFAULT_IGNORABLE for e in (lo, hi)}
R2_EDGES = sorted(_RANGE_EDGES | set(_EXTRA) | _EDGE_EXTRAS)


@pytest.mark.parametrize("cp", R2_EDGES, ids=lambda c: f"U+{c:04X}")
def test_every_hidden_character_class_is_stripped_and_cannot_split_a_credential(cp):
    ch = chr(cp)
    if not _is_hidden(cp):
        pytest.skip("not hidden")
    assert strip_controls(f"a{ch}b") == "ab"
    assert free_text(f"key {GHP[:10]}{ch}{GHP[10:]} end") == "key [redacted] end"
    assert free_text(f"key {AKIA_KEY[:9]}{ch}{AKIA_KEY[9:]} end") == "key [redacted] end"


def test_the_whole_code_space_is_stripped_exactly_as_the_rule_says():
    mismatches = []
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF or cp < 0xA0 or unicodedata.category(chr(cp)) in ("Cc",):
            continue
        stripped = strip_controls(f"a{chr(cp)}b") == "ab"
        # whitespace other than the listed ones collapses, never vanishes
        if stripped != _is_hidden(cp):
            mismatches.append(hex(cp))
    assert mismatches == []


@pytest.mark.parametrize("cp", [0x0600, 0x0605, 0x06DD, 0x070F, 0x08E2, 0x110BD])
def test_cf_characters_that_render_visibly_are_kept(cp):
    assert strip_controls(f"a{chr(cp)}1") == f"a{chr(cp)}1"
