"""AC-10: shared project keys (plan 3.9): suggest/claim refusals, concurrency, init seeds."""
import fcntl
import json
import os
import re
import resource
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import SCRIPTS
from wilib import keys

SKILL = SCRIPTS.parent
WI = str(SCRIPTS / "wi.py")


@pytest.fixture
def keys_file(tmp_path):
    p = tmp_path / "keys.json"
    p.write_text("[]\n", encoding="utf-8")
    return p


def wi(keys_file, *args, cwd=None):
    env = {**os.environ, "WI_KEYS_FILE": str(keys_file)}
    return subprocess.run([sys.executable, WI, *args], cwd=cwd, env=env,
                          capture_output=True, text=True)


def listing(keys_file):
    return json.loads(keys_file.read_text(encoding="utf-8"))


def test_claim_records_key_repo_date_and_pool_flag_and_tells_caller_to_commit(keys_file):
    r = wi(keys_file, "key", "claim", "GAL", "--repo", "graphmind-ai-lab")
    assert r.returncode == 0, r.stderr
    (entry,) = listing(keys_file)
    assert entry["key"] == "GAL" and entry["repo"] == "graphmind-ai-lab"
    assert entry["feeds_pool"] is True
    assert len(entry["claimed"]) == 10 and entry["claimed"][4] == "-"   # YYYY-MM-DD
    assert "commit" in r.stdout.lower()


def test_claim_no_pool_flag_records_false(keys_file):
    assert wi(keys_file, "key", "claim", "XYZ", "--repo", "r", "--no-pool").returncode == 0
    assert listing(keys_file)[0]["feeds_pool"] is False


def test_claim_refuses_a_listed_key_and_leaves_file_unchanged(keys_file):
    assert wi(keys_file, "key", "claim", "GAL", "--repo", "a").returncode == 0
    before = keys_file.read_text()
    r = wi(keys_file, "key", "claim", "GAL", "--repo", "b")
    assert r.returncode == 1 and "already" in r.stderr
    assert keys_file.read_text() == before


@pytest.mark.parametrize("key", ["FR", "AC", "TP", "R"])
def test_claim_refuses_reserved_keys(keys_file, key):
    r = wi(keys_file, "key", "claim", key, "--repo", "r")
    assert r.returncode == 1 and "reserved" in r.stderr
    assert listing(keys_file) == []


@pytest.mark.parametrize("key", ["K", "C"])     # the legacy prefixes are one letter: malformed
def test_claim_refuses_one_letter_legacy_prefixes_as_malformed(keys_file, key):
    r = wi(keys_file, "key", "claim", key, "--repo", "r")
    assert r.returncode == 1 and "malformed" in r.stderr
    assert listing(keys_file) == []


@pytest.mark.parametrize("content", [None, "{not json", '{"key": "GAL"}'])
def test_missing_corrupt_or_non_list_keys_file_is_a_clean_error_not_a_traceback(tmp_path, content):
    p = tmp_path / "keys.json"
    if content is not None:
        p.write_text(content)
    for args in (("key", "claim", "GAL", "--repo", "a"), ("key", "suggest", "gal market")):
        r = wi(p, *args)
        assert r.returncode == 1, (args, r.stderr)
        assert "Traceback" not in r.stderr
        assert r.stderr.startswith("wi: ") and "keys.json" in r.stderr
        assert r.stdout == ""
    assert (not p.exists()) if content is None else p.read_text() == content


@pytest.mark.parametrize("key", ["FR", "AC", "TP", "gal", "G", "TOOLONGX"])
def test_init_refuses_reserved_and_malformed_keys_and_creates_nothing(repo, keys_file, key):
    r = wi(keys_file, "init", "--key", key, cwd=repo)
    assert r.returncode == 1 and r.stderr.startswith("wi: ")
    assert not (repo / ".work-items").exists()


def test_init_accepts_a_key_listed_for_this_repo_without_claiming(repo, keys_file):
    # the tico flow is suggest -> claim -> init, so a listed key must not be refused by init
    assert wi(keys_file, "key", "claim", "GAL", "--repo", "r").returncode == 0
    assert wi(keys_file, "init", "--key", "GAL", cwd=repo).returncode == 0


@pytest.mark.parametrize("key", ["gal", "G", "GALAXYS", "GA1", "G-L", "GAL ", ""])
def test_claim_refuses_malformed_keys(keys_file, key):
    r = wi(keys_file, "key", "claim", key, "--repo", "r")
    assert r.returncode == 1 and "malformed" in r.stderr
    assert listing(keys_file) == []


def test_claim_accepts_boundary_lengths(keys_file):
    assert wi(keys_file, "key", "claim", "AB", "--repo", "r").returncode == 0
    assert wi(keys_file, "key", "claim", "ABCDEF", "--repo", "r").returncode == 0
    assert [e["key"] for e in listing(keys_file)] == ["AB", "ABCDEF"]


def test_claim_writes_only_keys_json(keys_file):
    d = keys_file.parent
    wi(keys_file, "key", "claim", "GAL", "--repo", "r")
    assert sorted(p.name for p in d.iterdir()) == ["keys.json"]


def test_claim_preserves_existing_entries_in_order(keys_file):
    wi(keys_file, "key", "claim", "AAA", "--repo", "one")
    wi(keys_file, "key", "claim", "BBB", "--repo", "two")
    assert [(e["key"], e["repo"]) for e in listing(keys_file)] == [("AAA", "one"), ("BBB", "two")]


def test_suggest_proposes_a_valid_key_and_never_writes(keys_file):
    before = keys_file.read_text()
    r = wi(keys_file, "key", "suggest", "graphmind ai lab")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "GAL"          # initials of the words
    assert keys_file.read_text() == before
    assert sorted(p.name for p in keys_file.parent.iterdir()) == ["keys.json"]


def test_suggest_skips_a_listed_key(keys_file):
    wi(keys_file, "key", "claim", "GAL", "--repo", "r")
    out = wi(keys_file, "key", "suggest", "graphmind ai lab").stdout.strip()
    assert out != "GAL" and out.isalpha() and out.isupper() and 2 <= len(out) <= 6


def test_suggest_skips_reserved_words(keys_file):
    # initials "AC" is reserved; the proposal must not be it
    out = wi(keys_file, "key", "suggest", "acme corp").stdout.strip()
    assert out not in {"AC", "FR", "TP", "R"} and out


def test_suggest_single_word_uses_leading_letters(keys_file):
    assert wi(keys_file, "key", "suggest", "salesperson").stdout.strip() == "SAL"


def test_suggest_with_no_letters_fails(keys_file):
    r = wi(keys_file, "key", "suggest", "123 !!")
    assert r.returncode == 1 and r.stdout == ""


CHILD = """
import sys, time
sys.path.insert(0, sys.argv[1])
from wilib import keys
keys._after_read = lambda: time.sleep(0.4)      # widen the read-check-write window
start = float(sys.argv[3])
time.sleep(max(0, start - time.time()))
try:
    keys.claim("GAL", "repo-" + sys.argv[4], path=sys.argv[2])
    print("won")
except keys.KeyRefused:
    print("lost")
"""


def test_two_concurrent_claims_of_one_key_exactly_one_wins(keys_file):
    start = time.time() + 1.0
    procs = [subprocess.Popen([sys.executable, "-c", CHILD, str(SCRIPTS), str(keys_file),
                               str(start), str(i)], stdout=subprocess.PIPE, text=True)
             for i in range(2)]
    outs = sorted(p.communicate()[0].strip() for p in procs)
    assert outs == ["lost", "won"]
    assert [e["key"] for e in listing(keys_file)] == ["GAL"]


def test_keys_path_defaults_to_the_skill_copy_through_a_symlink(tmp_path):
    link = tmp_path / "skills" / "work-items"
    link.parent.mkdir()
    link.symlink_to(SKILL)
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from wilib import keys; "
            "print(keys.keys_path())")
    env = {k: v for k, v in os.environ.items() if k != "WI_KEYS_FILE"}
    r = subprocess.run([sys.executable, "-c", code, str(link / "scripts")],
                       capture_output=True, text=True, env=env)
    assert Path(r.stdout.strip()) == SKILL / "keys.json"


def test_shipped_keys_json_is_a_valid_key_list():
    entries = json.loads((SKILL / "keys.json").read_text(encoding="utf-8"))
    assert isinstance(entries, list)
    listed = [e["key"] for e in entries]
    assert len(listed) == len(set(listed))                   # a key is claimed once
    for e in entries:
        assert set(e) == {"key", "repo", "claimed", "feeds_pool"}
        assert re.fullmatch(r"[A-Z]{2,6}", e["key"]) and e["key"] not in {"FR", "AC", "TP", "R"}


def test_init_seeds_defects_and_kaizen_and_does_not_touch_the_key_list(repo, keys_file):
    before = keys_file.read_text()
    r = wi(keys_file, "init", "--key", "ZZZ", cwd=repo)
    assert r.returncode == 0, r.stderr
    reg = [json.loads(l) for l in (repo / ".work-items" / "registry.jsonl").read_text().splitlines()]
    assert {(e["id"], e["title"]) for e in reg} == {("ZZZ-I01", "Defects"), ("ZZZ-I02", "Kaizen")}
    assert keys_file.read_text() == before          # init never claims (claim follows agreement)


# --- `wi key pool` (team-engagement plan U1, FR-5b) ---------------------------------------

THREE = [
    {"key": "AAA", "repo": "one", "claimed": "2026-01-01", "feeds_pool": True},
    {"key": "BBB", "repo": "two", "claimed": "2026-02-02", "feeds_pool": True, "note": "kept"},
    {"key": "CCC", "repo": "three", "claimed": "2026-03-03", "feeds_pool": False},
]


def as_written(entries):
    return json.dumps(entries, indent=2) + "\n"


@pytest.fixture
def three(keys_file):
    keys_file.write_text(as_written(THREE), encoding="utf-8")
    return keys_file


@pytest.mark.parametrize("key,shown", [("AAA", "on"), ("CCC", "off")])
def test_pool_without_a_value_prints_the_flag_and_writes_nothing(three, key, shown):
    before = (three.read_bytes(), three.stat().st_mtime_ns)
    r = wi(three, "key", "pool", key)
    assert r.returncode == 0, r.stderr
    assert r.stdout == shown + "\n"
    assert (three.read_bytes(), three.stat().st_mtime_ns) == before


@pytest.mark.parametrize("key,value,flag", [("BBB", "off", False), ("CCC", "on", True)])
def test_pool_sets_only_that_entrys_flag(three, key, value, flag):
    r = wi(three, "key", "pool", key, value)
    assert r.returncode == 0, r.stderr
    expected = [{**e, "feeds_pool": flag} if e["key"] == key else e for e in THREE]
    # byte-exact: other entries, extra fields, field order, a real JSON boolean, no leftovers
    assert three.read_text(encoding="utf-8") == as_written(expected)
    assert wi(three, "key", "pool", key).stdout == value + "\n"


def test_pool_set_tells_the_caller_to_commit_in_the_team_repo(three):
    r = wi(three, "key", "pool", "AAA", "off")
    assert f"commit {three} in the team repo" in r.stdout


@pytest.mark.parametrize("args", [("ZZZ",), ("ZZZ", "on"), ("ZZZ", "off")])
def test_pool_of_an_unlisted_key_exits_1_and_leaves_the_file_unchanged(three, args):
    before = three.read_bytes()
    r = wi(three, "key", "pool", *args)
    assert r.returncode == 1
    assert r.stderr.startswith("wi: ") and "ZZZ is not listed" in r.stderr
    assert r.stdout == ""
    assert three.read_bytes() == before


# AAA is listed: a shorter, longer, inner or lower-case spelling of it is another key
@pytest.mark.parametrize("key", ["AA", "AAAB", "BAAA", "aaa"])
@pytest.mark.parametrize("value", [(), ("off",)])
def test_pool_matches_a_listed_key_only_exactly(three, key, value):
    before = three.read_bytes()
    r = wi(three, "key", "pool", key, *value)
    assert r.returncode == 1 and r.stdout == ""
    assert f"{key} is not listed" in r.stderr
    assert three.read_bytes() == before


@pytest.mark.parametrize("args", [("GAL",), ("GAL", "off")])
def test_pool_with_a_missing_key_list_is_a_clean_error_and_creates_nothing(tmp_path, args):
    p = tmp_path / "keys.json"
    r = wi(p, "key", "pool", *args)
    assert r.returncode == 1 and r.stderr.startswith("wi: ") and "keys.json" in r.stderr
    assert not p.exists()


def test_pool_does_not_guess_a_flag_an_entry_does_not_carry(keys_file):
    keys_file.write_text('[{"key": "AAA"}]\n', encoding="utf-8")
    r = wi(keys_file, "key", "pool", "AAA")
    assert r.returncode == 1 and r.stdout == ""
    assert r.stderr.startswith("wi: ") and "feeds_pool" in r.stderr


# --- a flag that is not a plain true/false, or a key listed twice (review F1) ---------------

@pytest.mark.parametrize("flag", ["false", "off", "true", 0, 1, None])
def test_pool_refuses_a_flag_that_is_not_a_json_boolean_and_set_repairs_it(keys_file, flag):
    keys_file.write_text(as_written([{"key": "AAA", "feeds_pool": flag}]), encoding="utf-8")
    r = wi(keys_file, "key", "pool", "AAA")
    assert r.returncode == 1 and r.stdout == "" and "feeds_pool" in r.stderr
    assert wi(keys_file, "key", "pool", "AAA", "off").returncode == 0
    assert listing(keys_file)[0]["feeds_pool"] is False


def twice(first, second):
    return as_written([{"key": "AAA", "repo": "one", "feeds_pool": first},
                       {"key": "BBB", "repo": "two", "feeds_pool": True},
                       {"key": "AAA", "repo": "three", "feeds_pool": second}])


@pytest.mark.parametrize("first,second", [(True, False), (False, True), (True, "false")])
def test_pool_refuses_entries_of_one_key_that_do_not_agree(keys_file, first, second):
    keys_file.write_text(twice(first, second), encoding="utf-8")
    r = wi(keys_file, "key", "pool", "AAA")
    assert r.returncode == 1 and r.stdout == "" and "feeds_pool" in r.stderr


def test_pool_set_changes_every_entry_of_the_key(keys_file):
    keys_file.write_text(twice(True, True), encoding="utf-8")
    assert wi(keys_file, "key", "pool", "AAA", "off").returncode == 0
    assert keys_file.read_text(encoding="utf-8") == twice(False, False)
    assert wi(keys_file, "key", "pool", "AAA").stdout == "off\n"


@pytest.mark.parametrize("args", [("claim", "GAL", "--repo", "a"), ("suggest", "gal market"),
                                  ("pool", "GAL"), ("pool", "GAL", "off")])
@pytest.mark.parametrize("content", ['["x"]', "[null]", '[{"key": "GAL", "feeds_pool": true}, 1]'])
def test_a_non_object_entry_is_a_clean_error_and_changes_nothing(keys_file, args, content):
    keys_file.write_text(content, encoding="utf-8")
    r = wi(keys_file, "key", *args)
    assert r.returncode == 1 and r.stdout == ""
    assert r.stderr.startswith("wi: ") and "Traceback" not in r.stderr
    assert keys_file.read_text(encoding="utf-8") == content


# --- the list is never empty or partial (review F2) -----------------------------------------

WRITES = {"claim": ("claim", "DDD", "--repo", "four"), "set": ("pool", "AAA", "off")}


def no_room_to_write():
    """Child setup: any file write past 16 bytes fails (EFBIG), as on a full disk."""
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (16, 16))


@pytest.mark.parametrize("write", WRITES)
def test_a_failed_write_leaves_the_old_list_and_no_stray_file(three, write):
    before = three.read_bytes()
    env = {**os.environ, "WI_KEYS_FILE": str(three)}
    r = subprocess.run([sys.executable, "-B", WI, "key", *WRITES[write]], env=env,
                       capture_output=True, text=True, preexec_fn=no_room_to_write)
    assert r.returncode != 0 and "File too large" in r.stderr, r.stderr
    assert three.read_bytes() == before
    assert [p.name for p in three.parent.iterdir()] == ["keys.json"]


@pytest.mark.parametrize("write", WRITES)
def test_a_write_never_changes_the_bytes_a_reader_already_has_open(three, write):
    with three.open("rb") as reader:
        assert wi(three, "key", *WRITES[write]).returncode == 0
        assert reader.read() == as_written(THREE).encode()
    assert three.read_bytes() != as_written(THREE).encode()


@pytest.mark.parametrize("write", WRITES)
def test_a_write_keeps_the_file_mode_and_a_symlinked_list(three, tmp_path, write):
    three.chmod(0o664)
    link = tmp_path / "link.json"
    link.symlink_to(three)
    assert wi(link, "key", *WRITES[write]).returncode == 0
    assert link.is_symlink()
    assert three.read_bytes() != as_written(THREE).encode()
    assert stat.S_IMODE(three.stat().st_mode) == 0o664


# --- writers exclude each other although each write replaces the file ------------------------

def start(keys_file, *args):
    env = {**os.environ, "WI_KEYS_FILE": str(keys_file)}
    return subprocess.Popen([sys.executable, WI, "key", *args], env=env, text=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def wait_until_blocked(p):
    """Return once ``p`` waits for a flock, or has exited without ever doing so."""
    deadline = time.time() + 30
    while p.poll() is None:
        for line in Path("/proc/locks").read_text().splitlines():
            f = line.split()
            if f[1] == "->" and f[5] == str(p.pid):
                return
        assert time.time() < deadline, "child neither blocked nor exited"
        time.sleep(0.01)


@pytest.mark.parametrize("holder", ["claim", "set"])
def test_a_writer_waiting_for_another_keeps_both_changes(three, monkeypatch, holder):
    """The second writer is started between the first one's read and its write."""
    waiter = WRITES["set" if holder == "claim" else "claim"]
    started = []

    def meanwhile():
        started.append(start(three, *waiter))
        wait_until_blocked(started[0])

    monkeypatch.setattr(keys, "_after_read", meanwhile)
    if holder == "set":
        keys.set_pool("AAA", False, path=three)
    else:
        keys.claim("DDD", "four", path=three)
    (p,) = started
    assert p.wait(timeout=30) == 0
    after = {e["key"]: e["feeds_pool"] for e in listing(three)}
    assert after == {"AAA": False, "BBB": True, "CCC": False, "DDD": True}


def locked(path):
    f = path.open("r+b")
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def test_a_waiter_follows_the_list_through_two_replacements(three):
    held = locked(three)
    p = start(three, *WRITES["set"])
    wait_until_blocked(p)
    for key in ("EEE", "FFF"):          # stand in for two writers that finish ahead of it
        new = three.with_name("next.json")
        new.write_text(as_written(listing(three) + [{"key": key, "feeds_pool": True}]))
        next_held = locked(new)
        os.replace(new, three)
        held.close()
        held = next_held
        wait_until_blocked(p)
    held.close()
    assert p.wait(timeout=30) == 0
    after = {e["key"]: e["feeds_pool"] for e in listing(three)}
    assert after == {"AAA": False, "BBB": True, "CCC": False, "EEE": True, "FFF": True}


def test_a_waiter_does_not_recreate_a_list_removed_while_it_waited(three):
    held = locked(three)
    p = start(three, *WRITES["set"])
    wait_until_blocked(p)
    three.unlink()
    held.close()
    _, err = p.communicate(timeout=30)
    assert p.returncode == 1 and err.startswith("wi: ") and "not found" in err
    assert not three.exists()
