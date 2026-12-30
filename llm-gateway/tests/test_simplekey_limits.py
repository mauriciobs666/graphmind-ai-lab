"""The spending limits of the simple key mode (docs/plans/simple-hosted-key2.md §3.1, §3.2): the
limits file, what each row of the record counts, and the check before a call."""

import contextlib
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from gwstandin import anthropic, anthropic_error
from simple_key_env import (  # noqa: F401
    CASES,
    cases,
    home,
    limited,
    save_limits,
)
from simple_key_wire import cert, network, provider  # noqa: F401
from test_simplekey_rules import build_key_file, owned_by

from llmgateway import simplekey
from llmgateway.simplekey import (
    HostedStopped,
    LimitRefused,
    Limits,
    NotRecorded,
    SimpleKeyClient,
    SpendLog,
    read_figures,
    read_limits,
)

# pytest's fixtures are used by their argument names
# ruff: noqa: F811

SENT = {"max_tokens": 64, "thinking": {"type": "disabled"}}
BODY = 1000
BOUND = (BODY + 1024) * 100 + 64 * 500
COMMAND = "`llm-gateway/bin/simple-key limit --run <US$> --month <US$>`"
MESSAGES = CASES["limits_messages"]
ASK = [{"role": "user", "content": "What does the tent weigh?"}]


@pytest.fixture
def path(tmp_path):
    return tmp_path / "state" / "calls.sqlite3"


@pytest.fixture
def account(home):
    """The home, with `limits()` to set what it allows."""

    def limits(**amounts):
        save_limits(home, **amounts)

    limits()
    return limits


def begin(log, component="model-bench", run_id="r1", body_bytes=BODY, run_limit=None):
    return log.begin(
        component,
        run_id=run_id,
        settings=SENT,
        body_bytes=body_bytes,
        run_limit_nanousd=run_limit,
    )


def rows(path):
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute("SELECT * FROM simple_key_calls ORDER BY rowid")]


def refusal(log, **call):
    with pytest.raises(LimitRefused) as error:
        begin(log, **call)
    return error.value


def add(path, *, component="ccg", run_id=None, ts=None, cost=None, status=None, bound=None):
    """A row written here, not by the code under test; the record must exist."""
    with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute(
            "INSERT INTO simple_key_calls (id, ts, component, run_id, model, settings,"
            " price_version, cost_nanousd, http_status, bound_nanousd) VALUES"
            " (?, ?, ?, ?, 'm', 's', 'p', ?, ?, ?)",
            (os.urandom(8).hex(), ts or time.time(), component, run_id, cost, status, bound),
        )


def empty_record(path):
    """A record with no rows."""
    begin(SpendLog(path))
    with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("DELETE FROM simple_key_calls")


# --- the limits file ---


@pytest.mark.parametrize("case", cases("limits_files"))
def test_the_limits_file(case, tmp_path, monkeypatch):
    content = case["content"].replace("{pad}", " " * case.get("pad_length", 0))
    file = build_key_file(tmp_path, case, content)
    if "owner" in case:
        owned_by(monkeypatch, {"other": os.getuid() + 1, "root": 0}[case["owner"]])
    if case["outcome"] == "ok":
        assert read_limits(file) == Limits(case["run_nanousd"], case["month_nanousd"])
        return
    with pytest.raises(LimitRefused) as error:
        read_limits(file)
    assert error.value.reason == case["outcome"]
    assert str(error.value) == MESSAGES[case["outcome"]].replace("{path}", str(file))


def test_the_limits_file_is_where_the_table_says(home):
    save_limits(home, run=3, month=4)
    assert read_limits() == Limits(3, 4)
    assert (home / CASES["paths"]["limits"]).parent == simplekey.simple_dir()


def test_the_messages_fit_for_the_real_path_and_large_amounts():
    real = "/home/someone-with-a-long-name/.config/llmgateway/simple/limits.json"
    for text in MESSAGES.values():
        filled = text.replace("{path}", real)
        filled = filled.replace("{limit}", "1234567.123456789")
        assert len(filled.replace("{counted}", "1234567.123456789")) <= 300


@pytest.mark.parametrize("case", CASES["amounts"], ids=lambda c: c["shown"])
def test_how_an_amount_is_written(case):
    assert simplekey.format_usd(case["nanousd"]) == case["shown"]


@pytest.mark.parametrize(
    "text, nanousd",
    [("0", 0), ("0.25", 250_000_000), ("10", 10**10), ("2.", 2 * 10**9), (".5", 5 * 10**8),
     ("0.000000001", 1), ("007", 7 * 10**9), ("999999999999", 999999999999 * 10**9)],
)  # fmt: skip
def test_an_amount_typed_in_dollars(text, nanousd):
    assert simplekey.parse_usd(text) == nanousd


@pytest.mark.parametrize(
    "text",
    ["", ".", "nan", "NaN", "inf", "-inf", "Infinity", "-1", "-0", "+1", "1e3", "1_000", " 1", "1 ",
     "1\n", "1,5", "$1", "0x1", "true", "\u0661", "0.0000000001", "1000000000000"],
)  # fmt: skip
def test_an_amount_that_is_not_one(text):
    with pytest.raises(ValueError):
        simplekey.parse_usd(text)


@pytest.mark.parametrize(
    "content, reason",
    [(None, "limits-not-set"), ('{"run_nanousd": 5}', "limits-not-set"),
     ('{"month_nanousd": 5}', "limits-not-set"),
     ('{"run_nanousd": 5, "month_nanousd": -1}', "limits-unreadable"),
     ('{"run_nanousd": NaN, "month_nanousd": 5}', "limits-unreadable"),
     ('{"run_nanousd": 5, "month_nanousd": true}', "limits-unreadable")],
)  # fmt: skip
@pytest.mark.parametrize("component", ["model-bench", "ccg"])
def test_without_usable_limits_nothing_is_sent(provider, content, reason, component):
    env = provider()
    file = env.home / CASES["paths"]["limits"]
    if content is None:
        file.unlink()
    else:
        file.write_text(content)
    client = SimpleKeyClient(component, run_id="r1", run_limit_nanousd=10**9, **env.options)
    with pytest.raises(HostedStopped) as error:
        client.chat(ASK, max_tokens=64, timeout_s=5)
    assert error.value.reason == reason
    assert error.value.message == MESSAGES[reason].replace("{path}", str(file))
    assert COMMAND in error.value.message
    assert env.connections == 0 and not env.record.exists()


# --- what counts ---


@pytest.mark.parametrize("case", CASES["bound"]["cases"], ids=str)
def test_the_bound_of_a_new_row(path, limited, case):
    assert CASES["bound"]["margin_tokens"] == 1024
    log = SpendLog(path)
    sent = {"max_tokens": case["max_tokens"], "thinking": {"type": "disabled"}}
    log.begin("c", run_id=None, settings=sent, body_bytes=case["body_bytes"])
    assert [r["bound_nanousd"] for r in rows(path)] == [case["bound_nanousd"]]


@pytest.mark.parametrize("case", CASES["counting"]["cases"], ids=lambda c: c["name"])
def test_what_a_row_counts(path, account, case):
    empty_record(path)
    add(path, cost=case["cost_nanousd"], status=case["http_status"], bound=case["bound_nanousd"])
    add(path, cost=7)  # and the rows are summed
    total = case["counts"] + 7
    account(month=total)
    error = refusal(SpendLog(path))
    assert error.reason == "month-limit" and len(rows(path)) == 2
    assert f"US${simplekey.format_usd(total)} counted" in str(error)
    account(month=total + 1)
    begin(SpendLog(path))


@pytest.mark.parametrize("which", ["month", "run"])
@pytest.mark.parametrize("case", CASES["limit_checks"], ids=str)
def test_a_call_is_refused_when_what_is_spent_reaches_the_limit(path, account, case, which):
    empty_record(path)
    if case["spent"]:
        add(path, run_id="r1", cost=case["spent"])
    account(**{which: case["limit"]})
    if not case["refused"]:
        begin(SpendLog(path))
        return
    error = refusal(SpendLog(path))
    assert error.reason == f"{which}-limit"
    wanted = MESSAGES[f"{which}-limit"]
    wanted = wanted.replace("{limit}", simplekey.format_usd(case["limit"]))
    assert str(error) == wanted.replace("{counted}", simplekey.format_usd(case["spent"]))
    assert len(rows(path)) == bool(case["spent"])


def test_a_call_in_flight_already_counts_and_the_crossing_one_goes_through(path, account):
    account(month=BOUND + 1)
    log = SpendLog(path)
    begin(log)
    begin(log)  # BOUND is spent, one short of the limit
    assert refusal(log).reason == "month-limit" and len(rows(path)) == 2


def test_a_reply_replaces_its_bound_by_its_cost(path, account):
    account(month=BOUND)
    log = SpendLog(path)
    call_id = begin(log)
    refusal(log)
    usage = {"input_tokens": 1, "output_tokens": 1}
    log.finish(call_id, 200, read_figures({"model": CASES["model"], "usage": usage}))
    begin(log)


@pytest.mark.parametrize("case", CASES["who"], ids=str)
def test_who_has_a_run_limit(path, account, case):
    account(run=1)
    empty_record(path)
    add(path, component=case["component"], run_id=case["run_id"], cost=5)
    call = {"component": case["component"], "run_id": case["run_id"]}
    if case["run_limit"]:
        assert refusal(SpendLog(path), **call).reason == "run-limit"
    else:
        begin(SpendLog(path), **call)
        begin(SpendLog(path), run_limit=0, **call)  # nor can a caller give it one


def test_the_run_limit_counts_that_runs_rows_only(path, account):
    account(run=10)
    empty_record(path)
    add(path, component="model-bench", run_id="r2", cost=50)
    add(path, component="model-bench", run_id=None, cost=50)
    add(path, component="model-bench", run_id="r1", cost=9)
    begin(SpendLog(path))
    assert refusal(SpendLog(path)).reason == "run-limit"
    begin(SpendLog(path), run_id="r3")


def test_a_given_run_limit_replaces_the_stored_one_in_both_directions(path, account):
    account(run=10)
    empty_record(path)
    add(path, component="model-bench", run_id="r1", cost=10)
    assert refusal(SpendLog(path)).reason == "run-limit"
    begin(SpendLog(path), run_limit=11)
    account(run=10**12)
    assert refusal(SpendLog(path), run_limit=10).reason == "run-limit"


def test_the_month_is_named_when_both_are_reached(path, account):
    account(run=0, month=0)
    assert refusal(SpendLog(path)).reason == "month-limit"


# --- the month ---


@pytest.fixture
def zone(monkeypatch):
    def set_zone(name):
        monkeypatch.setenv("TZ", name)
        time.tzset()

    yield set_zone
    monkeypatch.undo()
    time.tzset()


@pytest.mark.parametrize("case", cases("month"))
def test_only_the_rows_of_the_calendar_month_count(path, account, zone, case):
    zone(case["tz"])
    empty_record(path)
    log = SpendLog(path, clock=lambda: case["now"])
    add(path, ts=case["start"] - 0.5, cost=1000)
    add(path, ts=case["next"], cost=1000)
    add(path, ts=case["start"], cost=10)
    add(path, ts=case["next"] - 0.5, cost=5)
    account(month=15)
    error = refusal(log)
    assert error.reason == "month-limit" and "US$0.000000015 counted" in str(error)
    account(month=16)
    begin(log)
    assert rows(path)[-1]["ts"] == case["now"]


# --- the record of version 1 ---


def version_1(path, statements=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
        for statement in (*CASES["upgrade"]["version_1"], *statements):
            db.execute(statement)
    path.chmod(0o600)


def shape(path):
    with contextlib.closing(sqlite3.connect(path)) as db:
        (version,) = db.execute("PRAGMA user_version").fetchone()
        columns = [c[1] for c in db.execute("PRAGMA table_info(simple_key_calls)")]
        return version, columns


def test_the_first_call_upgrades_a_record_of_version_1_and_keeps_its_rows(path, account):
    version_1(path)
    begin(SpendLog(path))
    assert shape(path) == (2, [c["name"] for c in CASES["table"]["columns"]])
    old, new = rows(path)
    assert (old["id"], old["bound_nanousd"], new["bound_nanousd"]) == ("old", None, BOUND)


def test_an_old_row_without_a_cost_counts_the_fixed_bound(path, account):
    version_1(path, [f"UPDATE simple_key_calls SET ts = {time.time()}"])
    account(month=CASES["counting"]["unbounded_nanousd"])
    assert refusal(SpendLog(path)).reason == "month-limit"
    account(month=CASES["counting"]["unbounded_nanousd"] + 1)
    begin(SpendLog(path))


def test_a_refused_call_changes_nothing_of_a_record_of_version_1(path, account):
    version_1(path)
    before = path.read_bytes()
    account(month=0)
    refusal(SpendLog(path))
    assert path.read_bytes() == before


def test_a_record_of_version_1_is_not_completed_without_being_upgraded(path, account):
    version_1(path)
    with pytest.raises(NotRecorded, match="version 1"):
        SpendLog(path).finish("old", 200)
    assert shape(path)[0] == 1


# --- through the client ---


def chat(env, component="model-bench", **options):
    client = SimpleKeyClient(
        component, sleep=lambda s: None, **{"run_id": "r1", **env.options, **options}
    )
    return client.chat(ASK, max_tokens=64, timeout_s=5)


def stopped(env, **call):
    with pytest.raises(HostedStopped) as error:
        chat(env, **call)
    return error.value


COST = 100 * 100 + 10 * 500  # the stand-in's usual reply


@pytest.mark.parametrize("which", ["run", "month"])
def test_a_call_at_the_limit_opens_no_connection_until_the_limit_is_raised(provider, which):
    env = provider(anthropic())
    save_limits(env.home, **{which: COST})
    chat(env)
    error = stopped(env)
    assert error.reason == f"{which}-limit" and env.connections == 1 and len(env.rows()) == 1
    save_limits(env.home, **{which: COST + 1})
    chat(env)
    assert env.connections == 2


def test_the_next_month_works_again(provider):
    env = provider(anthropic())
    save_limits(env.home, month=COST)
    chat(env)
    assert stopped(env).reason == "month-limit"
    with contextlib.closing(sqlite3.connect(env.record, isolation_level=None)) as db:
        db.execute("UPDATE simple_key_calls SET ts = ts - 40 * 86400")
    chat(env)
    assert env.connections == 2


def test_the_run_limit_given_to_the_client_is_the_one_checked(provider):
    env = provider(anthropic())
    save_limits(env.home, run=10**12)
    chat(env, run_limit_nanousd=COST)
    assert stopped(env, run_limit_nanousd=COST).reason == "run-limit" and env.connections == 1


def test_the_bound_of_a_sent_call_is_that_of_its_body(provider):
    env = provider(anthropic())
    chat(env)
    (sent,), (row,) = env.sent, env.rows()
    assert row["bound_nanousd"] == (len(sent["body"]) + 1024) * 100 + 64 * 500


def test_every_attempt_is_checked(provider):
    """A lost reply counts its bound, so the retry finds the run at its limit."""

    def lost(handler):
        handler.close_connection = True

    env = provider(lost, anthropic())
    save_limits(env.home, run=1)
    error = stopped(env)
    assert error.reason == "run-limit" and env.connections == 1 and len(env.rows()) == 1


def test_an_attempt_the_provider_refused_costs_nothing(provider):
    env = provider(anthropic_error(529, "overloaded_error", "Overloaded"), anthropic())
    save_limits(env.home, run=1)
    chat(env)
    assert env.connections == 2


@pytest.mark.parametrize("amount", [-1, True, 1.5, float("nan"), "5"])
def test_a_run_limit_that_is_no_amount_is_refused_at_once(provider, amount):
    env = provider()
    with pytest.raises(ValueError):
        SimpleKeyClient("model-bench", run_limit_nanousd=amount, **env.options)


# --- two processes at the line ---

SENDER = """
import sqlite3, ssl, sys, time
sys.path[:0] = sys.argv[5:]
import private_dir_block
private_dir_block.install_in_child()
import os, pwd
real = pwd.getpwuid(os.getuid())
entry = pwd.struct_passwd((*real[:5], sys.argv[4], real[6]))
pwd.getpwuid = lambda uid: entry

summed = []

class Slow(sqlite3.Connection):
    '''The other process gets every chance to come between the sum and the row.'''

    def execute(self, sql, *args):
        if sql.startswith("BEGIN") and summed:
            time.sleep(1)  # a transaction after the sum: the lock is free here
        found = super().execute(sql, *args)
        if sql.startswith("SELECT COALESCE(SUM"):
            summed.append(sql)
            time.sleep(0.5)
        return found

connect = sqlite3.connect
sqlite3.connect = lambda *a, **kw: connect(*a, **kw, factory=Slow)
from llmgateway.simplekey import HostedStopped, SimpleKeyClient
client = SimpleKeyClient("ccg", key_path=sys.argv[1], endpoint=sys.argv[2], environ={},
    tls=ssl.create_default_context(cafile=sys.argv[3]))
print("ready", flush=True)
sys.stdin.readline()
try:
    client.chat([{"role": "user", "content": "x"}], max_tokens=8, timeout_s=30)
    print("sent")
except HostedStopped as exc:
    print(exc.reason)
"""


def test_two_processes_at_the_line_send_one_call(provider, cert):
    env = provider(anthropic())
    save_limits(env.home, month=1)
    empty_record(env.record)
    here = Path(__file__).resolve().parent
    command = [sys.executable, "-c", SENDER, str(env.key_file), env.standin.url, cert[0]]
    command += [str(env.home), str(here.parent / "src"), str(here)]
    pipe = subprocess.PIPE
    both = [subprocess.Popen(command, stdin=pipe, stdout=pipe, text=True) for _ in range(2)]
    for process in both:
        assert process.stdout.readline() == "ready\n"
    for process in both:
        process.stdin.write("\n")
        process.stdin.flush()
    said = sorted(process.communicate(timeout=60)[0].strip() for process in both)
    assert said == ["month-limit", "sent"]
    assert env.connections == 1 and len(env.rows()) == 1
