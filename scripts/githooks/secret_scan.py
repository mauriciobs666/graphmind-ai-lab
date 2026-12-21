#!/usr/bin/env python3
"""Staged-diff secret scanner (stdlib only, Python 3.12).

Scans ONLY the added lines of `git diff --cached -U0` and the names of newly added files.
Never prints a matched value: a finding is `path:line  rule  fingerprint` where the
fingerprint is the length plus (for values of 12+ chars) the first 4 and last 2 characters.

Allowed forms: a value containing a placeholder word (fake/example/...), a sha256 entry in
`secret-scan-allow.txt`, a `path:` entry there, or (heuristic rules only) an inline
`secret-scan: allow <reason>` marker. Human escape: `git commit --no-verify`; agents must not use it.

Exit: 0 clean, 1 findings (blocks the commit), 2 could not run (also blocks).
"""
from __future__ import annotations

import fnmatch
import hashlib
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALLOW_FILE = HERE / "secret-scan-allow.txt"

ALLOW_MARKER = re.compile(r"secret-scan:\s*allow\s+\S+")
PLACEHOLDER = re.compile(r"fake|example|placeholder|dummy|redacted|changeme|your[-_]?(?:key|token)", re.I)


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern
    group: int = 0          # which group is the secret value
    check: str = ""         # extra predicate name, see _extra
    markable: bool = False  # heuristic rule: an inline allow marker may waive it (never a prefix-shaped key)


RULES = [
    Rule("anthropic-key", re.compile(r"(?<![A-Za-z0-9_-])sk-ant-[A-Za-z0-9_-]{20,}")),
    Rule("openai-key", re.compile(r"(?<![A-Za-z0-9_-])sk-(?!ant-)(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}"), check="mixed"),
    Rule("github-token", re.compile(r"(?<![A-Za-z0-9_])gh[pousr]_[A-Za-z0-9]{30,}")),
    Rule("github-pat", re.compile(r"(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{22,}")),
    Rule("aws-access-key", re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Za-z0-9])")),
    Rule("google-api-key", re.compile(r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{35}")),
    Rule("slack-token", re.compile(r"(?<![A-Za-z0-9])xox[abprs]-[A-Za-z0-9-]{10,}")),
    Rule("stripe-live-key", re.compile(r"(?<![A-Za-z0-9_])[sr]k_live_[A-Za-z0-9_-]{10,}")),
    Rule("private-key-header", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----")),
    Rule("url-credentials", re.compile(r"(?<![A-Za-z0-9+.-])[A-Za-z][A-Za-z0-9+.-]*://[^\s/:@'\"<>]+:([^\s/@'\"<>]{3,})@[^\s'\"<>]+"), group=1, check="urlpass", markable=True),
    Rule("bearer-token", re.compile(r"Authorization['\"]?\s*[:=]\s*['\"]?Bearer\s+([A-Za-z0-9._~+/=-]{20,})", re.I), group=1, check="notplaceholdervar", markable=True),
    Rule("secret-assignment", re.compile(
        r"(?<![A-Za-z0-9])[A-Za-z0-9_]*(?:_KEY|_TOKEN|_SECRET|_PASSWORD)['\"]?\s*[:=]\s*['\"]?([A-Za-z0-9+/=_-]{20,})", re.I),
        group=1, check="entropy", markable=True),
    # `password: ...`, `"apiKey": "..."`, `token = ...`: no underscore suffix, so stricter on the value
    Rule("secret-assignment-bare", re.compile(
        r"(?<![A-Za-z0-9_])[A-Za-z]*(?:key|token|secret|passw(?:or)?d)['\"]?\s*[:=]\s*['\"]?([A-Za-z0-9+/=]{20,64})(?![A-Za-z0-9+/=])", re.I),
        group=1, check="strong", markable=True),
]

_DATA_EXT = ("", ".json", ".yaml", ".yml", ".toml", ".env", ".txt", ".ini", ".cfg")
SENSITIVE_NAMES = [
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*",
    *[b + e for b in ("credentials", "secrets") for e in _DATA_EXT], "*.token", "*.cred", ".netrc", ".npmrc", "*.rdb",
    "kubeconfig", "*.kdbx", "gateway.toml",
]
SAFE_NAME_SUFFIXES = (".example", ".sample", ".template", ".pub")


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    fingerprint: str

    def render(self) -> str:
        return f"{self.path}:{self.line}  {self.rule}  {self.fingerprint}"


def fingerprint(value: str) -> str:
    if len(value) < 20:
        return f"len={len(value)}"
    return f"len={len(value)} {value[:2]}..."


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _entropy(s: str) -> float:
    return -sum(c / len(s) * math.log2(c / len(s)) for c in map(s.count, set(s)))


def _extra(check: str, value: str) -> bool:
    """True when the value should be reported (passes the rule's extra predicate)."""
    if check == "mixed":       # a key mixes digits and letters; plain hyphenated words do not
        return any(c.isdigit() for c in value) and any(c.isalpha() for c in value)
    if check == "urlpass":     # `user:pass@`, `${VAR}`, `<password>` style placeholders are not secrets
        if re.fullmatch(r"\d{1,5}", value):   # host:port@ , not user:pass@
            return False
        return not re.fullmatch(r"(?:pass(?:word)?|secret|x+|\*+|\$\{?\w+\}?|%s|\{\w*\}|\w*password\w*)", value, re.I)
    if check == "notplaceholdervar":
        return not value.startswith(("$", "<", "{"))
    if check == "entropy":
        return (any(c.isdigit() for c in value) and any(c.isalpha() for c in value)
                and _entropy(value) >= 3.5)
    if check == "strong":      # random-looking: digit, upper and lower case, high entropy; no identifier words
        return (any(c.isdigit() for c in value) and any(c.isupper() for c in value)
                and any(c.islower() for c in value) and _entropy(value) >= 4.4)
    return True


@dataclass
class Allow:
    hashes: set
    paths: list

    @classmethod
    def load(cls, path: Path = ALLOW_FILE) -> "Allow":
        hashes, paths = set(), []
        if path.exists():
            for raw in path.read_text().splitlines():
                raw = raw.strip()
                if not raw or raw.startswith("#"):
                    continue
                kind, _, rest = raw.partition(" ")
                if kind.startswith("sha256:"):
                    hashes.add(kind[7:].lower())
                elif kind.startswith("path:"):
                    paths.append(kind[5:])
        return cls(hashes, paths)

    def path_ok(self, p: str) -> bool:
        return any(fnmatch.fnmatchcase(p, g) for g in self.paths)


def _matches(text: str, allow: Allow) -> list[tuple[str, str]]:
    """[(rule, value)] for one line after the allow rules. Internal: values must not leave this module's callers."""
    marked = bool(ALLOW_MARKER.search(text))
    out = []
    for rule in RULES:
        if marked and rule.markable:
            continue
        for m in rule.pattern.finditer(text):
            value = m.group(rule.group)
            if rule.name == "private-key-header":
                out.append((rule.name, value))
                continue
            if PLACEHOLDER.search(value) or sha256(value) in allow.hashes or sha256(m.group(0)) in allow.hashes:
                continue
            if not _extra(rule.check, value):
                continue
            out.append((rule.name, value))
    return out


def scan_line(text: str, allow: Allow) -> list[tuple[str, str]]:
    """Return [(rule, fingerprint)] for one added line. Never returns the value itself."""
    return [(r, f"len={len(v)}" if r == "private-key-header" else fingerprint(v)) for r, v in _matches(text, allow)]


_HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_HEADER_PATH = re.compile(r"^\+\+\+ (?:b/)?(.*?)(?:\t.*)?$")


def scan_diff(diff: str, allow: Allow | None = None) -> list[Finding]:
    """Scan unified-diff text (-U0): added lines only. Hunk bodies are consumed by the line counts
    in their `@@` header, so a line's content can never be mistaken for a file header."""
    allow = allow or Allow.load()
    findings, path, lineno, skip = [], "", 0, False
    rem_old = rem_new = 0
    for raw in diff.split("\n"):
        if rem_old or rem_new:
            if raw.startswith("-") and rem_old:
                rem_old -= 1
            elif raw.startswith("+") and rem_new:
                rem_new -= 1
                if path and not skip:
                    for rule, fp in scan_line(raw[1:], allow):
                        findings.append(Finding(path, lineno, rule, fp))
                lineno += 1
            # "\ No newline at end of file" and anything else inside a hunk is ignored
            continue
        if raw.startswith("diff --git "):
            path, skip = "", False
        elif raw.startswith("+++ "):
            path = _HEADER_PATH.match(raw).group(1).strip('"')
            skip = path == "/dev/null" or allow.path_ok(path)
        elif (m := _HUNK.match(raw)):
            rem_old = int(m.group(1)) if m.group(1) is not None else 1
            lineno = int(m.group(2))
            rem_new = int(m.group(3)) if m.group(3) is not None else 1
    return findings


def scan_message(text: str, allow: Allow | None = None) -> list[Finding]:
    """Scan a commit message (comment lines starting `#` are dropped by git, so skipped here)."""
    allow = allow or Allow.load()
    return [Finding("commit message", n, rule, fp)
            for n, line in enumerate(text.split("\n"), 1) if not line.startswith("#")
            for rule, fp in scan_line(line, allow)]


def check_names(paths: list[str], allow: Allow | None = None) -> list[Finding]:
    """Flag newly added files whose name is on the sensitive list (e.g. a force-added .env)."""
    allow = allow or Allow.load()
    out = []
    for p in paths:
        base = os.path.basename(p)
        if allow.path_ok(p) or base.endswith(SAFE_NAME_SUFFIXES):
            continue
        if any(fnmatch.fnmatchcase(base, g) for g in SENSITIVE_NAMES):
            out.append(Finding(p, 0, "sensitive-filename", "added file"))
    return out


def _git(*args: str) -> str:
    r = subprocess.run(["git", "-c", "core.quotepath=off", *args], capture_output=True, text=True, errors="replace")
    if r.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()[:200]}")
    return r.stdout


def scan_staged() -> list[Finding]:
    allow = Allow.load()
    diff = _git("diff", "--cached", "--text", "-U0", "--no-color", "--no-ext-diff", "--no-renames")
    names = _git("diff", "--cached", "--name-only", "--diff-filter=A", "--no-renames").splitlines()
    return check_names(names, allow) + scan_diff(diff, allow)


def main(argv: list[str]) -> int:
    if argv[1:2] == ["--hash"]:   # print the sha256 of a value read from stdin (to build an allow entry)
        print(sha256(sys.stdin.read().rstrip("\n")))
        return 0
    try:
        if argv[1:2] == ["--msg"]:
            findings = scan_message(Path(argv[2]).read_text(errors="replace"))
        else:
            findings = scan_staged()
    except Exception as e:  # fail closed: a scanner that cannot run must not wave a commit through
        print(f"secret-scan: could not run ({e}); commit blocked", file=sys.stderr)
        return 2
    if not findings:
        return 0
    print("secret-scan: possible secret(s) in staged changes; commit blocked.", file=sys.stderr)
    for f in findings:
        print("  " + f.render(), file=sys.stderr)
    print("Values are never printed. Remove the secret and re-stage.\n"
          "HUMAN ONLY: a documented fake may be waived with an inline `secret-scan: allow <reason>` (heuristic\n"
          "rules only, never a provider-key shape) or a sha256 entry in scripts/githooks/secret-scan-allow.txt;\n"
          "last resort: git commit --no-verify.\n"
          "AGENTS: never add a marker or an allow entry and never use --no-verify; STOP and report the finding.",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
