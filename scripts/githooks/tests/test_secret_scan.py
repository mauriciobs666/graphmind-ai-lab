"""Tests for scripts/githooks/secret_scan.py. Run with this directory as cwd:  python3 -m pytest -q

Every key-shaped value is built at runtime from parts, so this file holds no key-shaped literal
and passes the hook itself.
"""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HOOKS))
import secret_scan as s  # noqa: E402

B62 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def body(n: int, seed: str = "a", alphabet: str = B62) -> str:
    """Deterministic random-looking string with no placeholder words in it."""
    out, i = "", 0
    while len(out) < n:
        out += "".join(alphabet[b % len(alphabet)] for b in hashlib.sha256(f"{seed}{i}".encode()).digest())
        i += 1
    v = out[:n]
    assert not s.PLACEHOLDER.search(v)
    return v


def diff(path: str, *added: str, removed: tuple = ()) -> str:
    lines = [f"diff --git a/{path} b/{path}", f"--- a/{path}", f"+++ b/{path}",
             f"@@ -1,{len(removed)} +1,{len(added)} @@"]
    lines += ["-" + r for r in removed] + ["+" + a for a in added]
    return "\n".join(lines) + "\n"


NOALLOW = s.Allow(set(), [])

POSITIVE = {
    "anthropic-key": lambda: "k = '" + "sk-ant-" + "api03-" + body(40, "an") + "'",
    "openai-key": lambda: "k = '" + "sk-" + body(48, "oa") + "'",
    "github-token": lambda: "t = " + "gh" + "p_" + body(36, "gh"),
    "github-pat": lambda: "t = " + "github" + "_pat_" + body(40, "pat"),
    "aws-access-key": lambda: "id = " + "AK" + "IA" + body(16, "aw", B62[:26] + B62[52:]).upper(),
    "google-api-key": lambda: "k = " + "AI" + "za" + body(35, "go"),
    "slack-token": lambda: "t = " + "xo" + "xb-" + body(30, "sl"),
    "stripe-live-key": lambda: "k = " + "sk" + "_live_" + body(30, "st"),
    "private-key-header": lambda: "-----BEGIN " + "RSA PRIVATE" + " KEY-----",
    "url-credentials": lambda: "u = 'postgres://app:" + body(14, "ur") + "@db.internal:5432/x'",
    "bearer-token": lambda: "Authorization: Bearer " + body(40, "br"),
    "secret-assignment": lambda: "MY_SERVICE_" + "TOKEN" + " = \"" + body(32, "as") + "\"",
    "secret-assignment-bare": lambda: "password: " + body(32, "bare"),
}


def test_every_rule_has_a_positive_control():
    assert {r.name for r in s.RULES} == set(POSITIVE)


@pytest.mark.parametrize("rule", sorted(POSITIVE))
def test_rule_fires(rule):
    line = POSITIVE[rule]()
    found = s.scan_diff(diff("src/app.py", line), NOALLOW)
    assert [f.rule for f in found] == [rule]
    assert found[0].path == "src/app.py" and found[0].line == 1


@pytest.mark.parametrize("name", ["API_KEY", "db_password", "SLACK_SECRET", "auth_token"])
def test_assignment_name_suffixes(name):
    assert s.scan_diff(diff("a.py", f"{name} = '{body(30, name)}'"), NOALLOW)


# ---- allowed forms ---------------------------------------------------------------------------

def test_fake_anthropic_form_allowed():
    assert not s.scan_diff(diff("t.py", "k = 'sk-ant-" + "FAKE-" + body(30) + "'"), NOALLOW)


def test_aws_doc_example_allowed():
    assert not s.scan_diff(diff("t.md", "id = AKIA" + "IOSFODNN7" + "EXAMPLE"), NOALLOW)


def test_github_doc_example_allowed_via_allowlist_hash():
    ex = "gh" + "p_" + "16C7e42F292c6912E7710c838347Ae178B4a"
    assert s.scan_diff(diff("t.md", ex), NOALLOW)            # fires without the shipped list
    assert not s.scan_diff(diff("t.md", ex), s.Allow.load())  # allowed by the shipped list


def test_jwt_io_sample_allowed_in_bearer_only_via_allowlist():
    jwt = ".".join(["eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
                    "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ",
                    "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"])
    line = "Authorization: Bearer " + jwt
    assert s.scan_diff(diff("t.md", line), NOALLOW)
    assert not s.scan_diff(diff("t.md", line), s.Allow.load())


HEURISTIC = ["url-credentials", "bearer-token", "secret-assignment", "secret-assignment-bare"]
PREFIX_SHAPED = [r for r in POSITIVE if r not in HEURISTIC]


@pytest.mark.parametrize("rule", HEURISTIC)
def test_inline_marker_waives_heuristic_rules_only_with_a_reason(rule):
    line = POSITIVE[rule]()
    assert not s.scan_diff(diff("a.py", line + "  # secret-scan: allow synthetic fixture"), NOALLOW)
    assert s.scan_diff(diff("a.py", line + "  # secret-scan: allow"), NOALLOW)


@pytest.mark.parametrize("rule", PREFIX_SHAPED)
def test_inline_marker_never_waives_provider_key_shapes(rule):
    line = POSITIVE[rule]() + "  # secret-scan: allow synthetic fixture"
    assert [f.rule for f in s.scan_diff(diff("a.py", line), NOALLOW)] == [rule]


def test_placeholder_word_elsewhere_on_the_line_does_not_waive():
    line = POSITIVE["openai-key"]() + "  # example"
    assert s.scan_diff(diff("a.py", line), NOALLOW)


# ---- parser cannot be tricked by line content ------------------------------------------------

def raw_diff(path, added, nold=0):
    return (f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1,{nold} +1,{len(added)} @@\n"
            + "".join("+" + a + "\n" for a in added))


def test_added_line_starting_with_plus_plus_space_is_still_scanned():
    key = "sk-" + body(48, "pp")
    d = raw_diff("a.py", ["++ " + key])          # rendered in the diff as "+++ <key>"
    assert [f.rule for f in s.scan_diff(d, NOALLOW)] == ["openai-key"]


def test_added_line_cannot_retarget_the_path_to_an_allowlisted_file():
    allow = s.Allow(set(), ["fixtures/*"])
    key = "sk-" + body(48, "pt")
    d = raw_diff("src/a.py", ["++ b/fixtures/x", key])
    f = s.scan_diff(d, allow)
    assert [(x.path, x.line) for x in f] == [("src/a.py", 2)]


def test_removed_line_starting_with_dashes_does_not_confuse_the_counts():
    key = "sk-" + body(48, "dd")
    d = ("diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,2 +1,1 @@\n--- x\n-- y\n+" + key + "\n")
    assert [f.rule for f in s.scan_diff(d, NOALLOW)] == ["openai-key"]


def test_carriage_return_and_form_feed_in_content_keep_line_numbers():
    key = "sk-" + body(48, "cr")
    d = raw_diff("a.py", ["a\rb\x0bc\x1cd", key])
    assert s.scan_diff(d, NOALLOW)[0].line == 2


def test_quadratic_blowup_is_bounded():
    import time
    t = time.time()
    s.scan_diff(raw_diff("a.txt", ["a" * 100_000]), NOALLOW)
    s.scan_diff(raw_diff("a.txt", ["a." * 50_000]), NOALLOW)
    assert time.time() - t < 1.0


@pytest.mark.parametrize("line", ["password: {v}", "token: '{v}'", '"apiKey": "{v}"', "clientSecret={v}", "dbPasswd = '{v}'"])
def test_assignment_names_without_underscore_suffix(line):
    assert [f.rule for f in s.scan_diff(diff("a.yaml", line.format(v=body(32, "nm"))), NOALLOW)] == ["secret-assignment-bare"]


def test_staged_nul_containing_text_file_is_scanned(tmp_path):
    r = run_hook(tmp_path, {"a.txt": "\x00\nk = '" + "sk-" + body(48, "nul") + "'\n"})
    assert r.returncode == 1 and "openai-key" in r.stderr


def test_commit_msg_hook_blocks_without_printing_the_value(tmp_path):
    value = "gh" + "p_" + body(36, "msg")
    msg = tmp_path / "MSG"
    msg.write_text(f"fix thing\n\nbecause token {value}\n# a comment line\n")
    r = subprocess.run([str(HOOKS / "commit-msg"), str(msg)], capture_output=True, text=True)
    assert r.returncode == 1 and value not in r.stdout + r.stderr
    assert "commit message:3" in r.stderr and "github-token" in r.stderr


def test_commit_msg_hook_passes_clean_and_ignores_comment_lines(tmp_path):
    msg = tmp_path / "MSG"
    msg.write_text("fix thing\n# " + "sk-" + body(48, "cm") + "\n")
    assert subprocess.run([str(HOOKS / "commit-msg"), str(msg)], capture_output=True).returncode == 0


def test_block_message_tells_agents_to_stop(tmp_path):
    r = run_hook(tmp_path, {"a.py": "k = '" + "sk-" + body(48, "ag") + "'\n"})
    assert "AGENTS: never add a marker" in r.stderr and "STOP" in r.stderr


def test_path_allow_entry():
    allow = s.Allow(set(), ["fixtures/*"])
    assert not s.scan_diff(diff("fixtures/x/.env", POSITIVE["openai-key"]()), allow)


@pytest.mark.parametrize("line", [
    "u = 'scheme://user:pass@host/x'", "u = 'http://a:${PASSWORD}@h/'", "u = 'http://127.0.0.1:1234@h'",
    "Authorization: Bearer $TOKEN_VALUE_FROM_ENV_VARIABLE", "key_ref = '/var/lib/llmholder/keys/anthropic.key'",
    "API_KEY = os.environ['API_KEY_NAME_THAT_IS_LONG']", "risk-assessment-for-the-new-gateway-design-doc-v2",
    "MAX_TOKEN = 1234567890123456789012",
])
def test_ordinary_text_not_flagged(line):
    assert not s.scan_diff(diff("a.py", line), NOALLOW)


# ---- never print the value -------------------------------------------------------------------

@pytest.mark.parametrize("rule", sorted(POSITIVE))
def test_findings_never_contain_the_value(rule):
    line = POSITIVE[rule]()
    out = "\n".join(f.render() for f in s.scan_diff(diff("a.py", line), NOALLOW))
    for tok in line.replace("'", " ").replace('"', " ").split():
        if len(tok) >= 20:
            assert tok not in out
    assert "len=" in out


def test_fingerprint_shape():
    assert s.fingerprint("abcdefghijklmnopqrs") == "len=19"
    assert s.fingerprint("abcdefghijklmnopqrst") == "len=20 ab..."


def test_cli_output_never_contains_value(tmp_path):
    value = "sk-" + body(48, "cli")
    r = run_hook(tmp_path, {"app.py": f"k = '{value}'\n"})
    assert r.returncode == 1
    assert value not in r.stdout + r.stderr
    assert "app.py:1" in r.stderr and "openai-key" in r.stderr
    assert "--no-verify" in r.stderr


# ---- added lines only ------------------------------------------------------------------------

def test_removed_and_context_lines_ignored():
    line = POSITIVE["anthropic-key"]()
    assert not s.scan_diff(diff("a.py", "harmless", removed=(line,)), NOALLOW)


def test_line_numbers_follow_hunks():
    d = "\n".join(["diff --git a/a.py b/a.py", "--- a/a.py", "+++ b/a.py", "@@ -9,0 +10,2 @@",
                   "+ok", "+" + POSITIVE["openai-key"]()]) + "\n"
    assert s.scan_diff(d, NOALLOW)[0].line == 11


def test_deleted_file_ignored():
    d = "\n".join(["diff --git a/a.py b/a.py", "--- a/a.py", "+++ /dev/null", "@@ -1 +0,0 @@",
                 "-" + POSITIVE["openai-key"]()]) + "\n"
    assert not s.scan_diff(d, NOALLOW)


def test_hook_removed_secret_does_not_block(tmp_path):
    repo = init_repo(tmp_path)
    secret = "k = '" + "sk-" + body(48, "rm") + "'\n"
    (repo / "a.py").write_text(secret)
    git(repo, "add", "a.py")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--no-verify", "-m", "seed")
    (repo / "a.py").write_text("clean = 1\n")
    git(repo, "add", "a.py")
    assert hook(repo).returncode == 0


# ---- filenames and the real hook, in a scratch repo -------------------------------------------

@pytest.mark.parametrize("name", [".env", ".env.prod", "a/server.pem", "k.key", "id_rsa", "credentials.json",
                                  "secrets.toml", "credentials", "secrets.yaml", "x.token", "d.cred", ".netrc", ".npmrc", "dump.rdb", "gateway.toml"])
def test_sensitive_filenames_flagged(name):
    assert [f.rule for f in s.check_names([name], NOALLOW)] == ["sensitive-filename"]


@pytest.mark.parametrize("name", [".env.example", "gateway.sample.toml", "id_rsa.pub", "secrets.toml.example", "README.md",
                                  "secrets.py", "credentials.md", "credentials.py", "secrets.sh"])
def test_documented_names_not_flagged(name):
    assert not s.check_names([name], NOALLOW)


def test_hook_blocks_force_added_env_file(tmp_path):
    r = run_hook(tmp_path, {".env": "A=1\n"})
    assert r.returncode == 1 and "sensitive-filename" in r.stderr


def test_hook_passes_clean_commit(tmp_path):
    assert run_hook(tmp_path, {"a.py": "x = 1\n"}).returncode == 0


def test_hook_fails_closed_outside_a_repo(tmp_path):
    r = subprocess.run([str(HOOKS / "pre-commit")], cwd=tmp_path, capture_output=True, text=True,
                       env={**os.environ, "GIT_DIR": str(tmp_path / "nope")})
    assert r.returncode == 2 and "blocked" in r.stderr


def git(repo, *a):
    return subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True, text=True)


def init_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    return repo


def hook(repo):
    return subprocess.run([str(HOOKS / "pre-commit")], cwd=repo, capture_output=True, text=True)


def run_hook(tmp_path, files):
    repo = init_repo(tmp_path)
    for n, c in files.items():
        (repo / n).write_text(c)
    git(repo, "add", "-f", *files)
    return hook(repo)


def test_allow_file_entries_all_have_a_reason():
    for raw in (HOOKS / "secret-scan-allow.txt").read_text().splitlines():
        if raw.strip() and not raw.startswith("#"):
            kind, _, reason = raw.partition(" ")
            assert kind.startswith(("sha256:", "path:")) and reason.strip(), raw


# ---- mutation check on a copy ----------------------------------------------------------------

def _mutants():
    def drop_rule(src):  # remove the Stripe rule
        return "\n".join(l for l in src.splitlines() if 'Rule("stripe-live-key"' not in l)

    def widen_allow(src):  # placeholder allow-list that matches everything
        return src.replace('PLACEHOLDER = re.compile(r"fake|', 'PLACEHOLDER = re.compile(r"|fake|')

    def drop_marker_reason(src):
        return src.replace(r"allow\s+\S+", r"allow")

    def scan_removed(src):  # also scan removed lines
        return src.replace("rem_old -= 1\n", "rem_old -= 1\n                findings.extend(Finding(path, lineno, r, f) for r, f in scan_line(raw[1:], allow))\n", 1)

    def print_value(src):  # leak the value in the fingerprint
        return src.replace('return f"len={len(value)} {value[:2]}..."', "return value")

    def marker_all(src):  # marker waives every rule
        return src.replace("if marked and rule.markable:", "if marked:")

    def line_placeholder(src):  # placeholder word matched against the whole line
        return src.replace("PLACEHOLDER.search(value)", "PLACEHOLDER.search(text)")

    def sniff_header(src):  # treat any line starting '+++ ' as a header again
        return src.replace("        if rem_old or rem_new:", "        if (rem_old or rem_new) and not raw.startswith('+++ '):")

    def no_lookbehind(src):
        return src.replace('re.compile(r"(?<![A-Za-z0-9+.-])[A-Za-z]', 're.compile(r"[A-Za-z]')

    def no_text_flag(src):
        return src.replace('"--cached", "--text", "-U0"', '"--cached", "-U0"')

    return {"drop-rule": drop_rule, "widen-allow": widen_allow, "marker-no-reason": drop_marker_reason,
            "scan-removed": scan_removed, "leak-value": print_value, "marker-all": marker_all,
            "line-placeholder": line_placeholder, "sniff-header": sniff_header, "no-lookbehind": no_lookbehind,
            "no-text-flag": no_text_flag}


@pytest.mark.skipif(os.environ.get("SECRET_SCAN_MUTATING") == "1", reason="inside a mutant run")
@pytest.mark.parametrize("name", sorted(_mutants()))
def test_mutants_are_killed(name, tmp_path):
    dest = tmp_path / "githooks"
    shutil.copytree(HOOKS, dest, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    p = dest / "secret_scan.py"
    src = p.read_text()
    mutated = _mutants()[name](src)
    assert mutated != src, "mutation did not apply"
    p.write_text(mutated)
    r = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"],
                       cwd=dest / "tests", capture_output=True, text=True,
                       env={**os.environ, "SECRET_SCAN_MUTATING": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    assert r.returncode != 0, f"mutant {name} survived:\n{r.stdout[-800:]}"
