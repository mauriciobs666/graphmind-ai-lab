"""Text that others wrote, made fit to be shown: program names, settings, stderr and log lines."""

from __future__ import annotations

import re

_SECRETS = (
    (re.compile(r"""(://)[^\s"'<>]*@"""), r"\1***@"),  # user:password@ of an address
    (re.compile(r"\b(?:sk|pk|rk|ghp|gho|ghs|glpat|hf|xox[abprs])[-_][A-Za-z0-9_-]{8,}"), "***"),
    (re.compile(r"""(?i)((?:api[-_]?key|password|passwd|secret|token|authorization)["']?\s?[=:]\s*["']?)"""
                r"""(?:(?:bearer|basic)\s+)?[^\s"',;]+"""), r"\1***"),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1***"),
)


def masked(text: str) -> str:
    """Without what looks like a password or a key. A help against accidents, no guarantee."""
    for pattern, instead in _SECRETS:
        text = pattern.sub(instead, text)
    return text


def shown(text: object, limit: int = 600) -> str:
    """One line of printable characters, without what looks like a credential."""
    line = " ".join(masked(str(text)).split())
    return "".join(c for c in line if c.isprintable())[:limit]
