"""Text that others wrote, made fit to be shown: program names, settings, stderr and log lines.

First colours and control characters go, then what looks like a credential is masked, and only then is
the text cut: in another order a colour hides a `password=`, or a cut takes away what marks a secret.
Every pattern here takes time in proportion to the text.
"""

from __future__ import annotations

import re

_COLOUR = re.compile(r"\x1b\[[0-9;:]*[mK]")
_HIDDEN = "***"

# A quoted value to its closing quote, or to the end of the line when it has none; else one word.
_VALUE = r"""(?:"(?:\\.|[^"\\\n])*"?|'[^'\n]*'?|[^\s"']+)"""
_BEGIN, _END = (r"-----" + word + r" [A-Z ]{0,30}PRIVATE KEY-----" for word in ("BEGIN", "END"))

_SECRETS = (
    (re.compile(rf"(?s)({_BEGIN}).*?(?:{_END}|\Z)"), r"\1 ***"),
    (re.compile(rf"(?m)(?:^[A-Za-z0-9+/=]{{16,}}\n)+(?={_END})"), "***\n"),  # its head was cut off
    (re.compile(r"\b(?:(?:sk|pk|rk|ghp|gho|ghs|glpat|hf|xox[abprs])[-_]|github_pat_|AIza)[A-Za-z0-9_-]{8,}"), _HIDDEN),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}(?:\.[A-Za-z0-9_-]*)?"), _HIDDEN),  # a JWT
    (re.compile(r"""(?i)((?:(?:api|access|secret|private|signing|encryption)[-_]?key|password|passwd|passphrase|"""
                r"""_pass|_auth|secret|token|authorization)["']?\s?[=:]\s*(?:(?:bearer|basic)\s+)?)""" + _VALUE), r"\1***"),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1***"),
    # Options and lines without a `=`: --password X, and Redis's `requirepass X`, `AUTH [user] X` and
    # `ACL SETUSER user ... >X`.
    (re.compile(r"(?i)(--?[a-z-]{0,30}(?:password|passwd|passphrase|pass|secret|token|api-key)\s+)" + _VALUE), r"\1***"),
    (re.compile(r"(?i)\b((?:requirepass|masterauth)\s+)" + _VALUE), r"\1***"),
    (re.compile(r"\b(AUTH\s+)" + _VALUE + r"(?:[ \t]+" + _VALUE + ")?"), r"\1***"),
    (re.compile(r"(?i)(\bsetuser\b[^\n>]{0,300}\s>)\S+"), r"\1***"),
)
_WORD = re.compile(r"""[^\s"'<>]+""")


def plain(line: str) -> str:
    """Without colours and control characters."""
    return "".join(c for c in _COLOUR.sub("", line) if c.isprintable())


def _address(word: re.Match) -> str:
    """user:password@ of an address: from its `://` to the last `@`."""
    text = word[0]
    begins, ends = text.find("://"), text.rfind("@")
    return f"{text[:begins + 3]}{_HIDDEN}{text[ends:]}" if 0 <= begins < ends else text


def masked(text: str) -> str:
    """Without what looks like a password or a key. A help against accidents, no guarantee. `text` is
    `plain` already."""
    text = _WORD.sub(_address, text)
    for pattern, instead in _SECRETS:
        text = pattern.sub(instead, text)
    return text


def quoted(text: object, limit: int = 600) -> str:
    """A name that another program or person chose, in marks that it cannot leave: it could read like the
    command's own words."""
    return f"‹{shown(str(text).replace('‹', '').replace('›', ''), limit)}›"


def shown(text: object, limit: int = 600) -> str:
    """One line of printable characters, without what looks like a credential."""
    line = plain(" ".join(str(text).split()))
    most = max(4096, 4 * limit)
    if len(line) > most:  # what is left of an address could have lost its `@`
        head, _, last = line[:most].rpartition(" ")
        line = f"{head} {re.sub('://.*', '://' + _HIDDEN, last)}"
    return masked(line).strip()[:limit]
