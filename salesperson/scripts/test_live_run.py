"""Offline tests for live_run.py and for the older live scripts that use it, each run whole against
the shop of fake_shop.py.

    python3 -m unittest salesperson/scripts/test_live_run.py -v
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fake_shop as fake  # noqa: E402
import language_salience_probe as probe  # noqa: E402
import live_run  # noqa: E402
import load_demo  # noqa: E402
import paid_run  # noqa: E402
import refire_probe  # noqa: E402
import routing_smoke  # noqa: E402
from fake_shop import HAIKU, FakeShop  # noqa: E402
from shop_agent_scripts import Scripts  # noqa: E402

SCRIPTS = Scripts.load()
SHM = "/dev/shm" if os.path.isdir("/dev/shm") else None


def run_probe(argv, **seams):
    """`main` of the probe and of refire_probe have no seams; their `cmd_run` has."""
    module = refire_probe if "--schedule" in argv else probe
    cmd_run = module.cmd_run
    with mock.patch.object(module, "cmd_run", lambda a: cmd_run(a, **seams)):
        return module.main(argv)


#: How to start each script, the turns of its first conversation, and how many conversations it has.
SCRIPTS_RUN = {
    "probe": (run_probe, ["run", "--trials", "2", "--turns", "2", "--languages", "en,es"], 4, 2),
    "refire": (run_probe, ["run", "--schedule", "distinct-immediate", "--repeat", "2", "--languages", "en"], None, 2),
    "routing": (routing_smoke.main, ["--languages", "en,es"], 3, 2),
    "load": (load_demo.main, ["live", "--concurrencies", "1,2"], 3, 1),
}


class LiveScriptTests(unittest.TestCase):
    def setUp(self):
        self.new_folder()

    def new_folder(self, **how):
        folder = tempfile.TemporaryDirectory(dir=SHM)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.shop, self.elsewhere = FakeShop(self.folder, SCRIPTS, **how), False
        (self.folder / "models.json").write_text('{"models": {"stub/shop": {"price": {"input": 3, "output": 7}}}}')

    def address(self, process, base_url):
        self.asked.append((process, base_url))
        if self.elsewhere:
            raise paid_run.Stop("refused", "another program answers")

    def run_it(self, script, *more, env=(), graph="the shop", **options):
        self.asked: list[tuple] = []
        main, argv, _, _ = SCRIPTS_RUN[script]
        given = {"--out": self.folder / "out.jsonl", "--record": self.shop.record, "--ws": "x", "--graph-port": 1,
                 "--expect-model": HAIKU, "--budget": "14.50",
                 **{"--" + k.replace("_", "-"): v for k, v in options.items()}}
        argv = [*argv, *more, *(x for k, v in given.items() if v is not None
                                for x in ([k] if v is True else [k, str(v)]))]
        env = {"FALKORCHAT_SPEND_DB": str(self.shop.spend_path), "FALKORCHAT_STOREFRONT_PRESENTER_KEY": "k",
               "FALKORCHAT_MODEL_CONFIG": str(self.folder / "models.json"), **dict(env)}
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err), \
                mock.patch.object(probe, "http_json", self.shop.http_json), \
                mock.patch.object(load_demo, "http_json", self.shop.http_json), \
                mock.patch.object(probe, "POLL_INTERVAL_S", 0), mock.patch.object(load_demo, "POLL_INTERVAL_S", 0), \
                mock.patch.object(probe, "lmstudio_snapshot", lambda _url: {}), \
                mock.patch.object(paid_run, "LOCK_WAIT_S", 0), \
                mock.patch.object(paid_run, "check_code", lambda _commit, _overlay: None), \
                mock.patch.object(paid_run, "check_address", self.address):
            code = main(argv, request=self.shop.request, graph=graph and self.shop)
        self.said = out.getvalue() + err.getvalue()
        return code

    def each(self):
        for script in SCRIPTS_RUN:
            with self.subTest(script):
                self.new_folder()
                yield script

    def test_each_runs_to_its_end(self):
        for script in self.each():
            self.assertEqual(self.run_it(script), 0, self.said)
            self.assertTrue(self.shop.sent)
            rows = [json.loads(r) for r in (self.folder / "out.jsonl.money/runner.jsonl").read_text().splitlines()]
            self.assertEqual(sum(r["event"] == "end" for r in rows), SCRIPTS_RUN[script][3])
            self.assertEqual(rows[-1]["event"], "finished")

    def test_each_refuses_to_start(self):
        for script in self.each():
            for options, said in (({"expect_model": None}, "--expect-model"), ({"budget": None}, "--budget"),
                                  ({"expect_model": "stub/shop"}, "not stub/shop"), ({"dry_run": True}, "real"),
                                  ({"record": self.folder / "none"}, "no turn record"),
                                  ({"env": {"FALKORCHAT_SPEND_DB": str(self.folder / "x.test.sqlite3")}}, "test spending")):
                self.assertEqual(self.run_it(script, **options), 2, self.said)
                self.assertIn(said, self.said)
            self.shop.start(processId=2 ** 22 + 1)
            self.assertEqual(self.run_it(script), 2)
            self.assertIn("not running", self.said)
            self.assertEqual(self.shop.sent, [])

    def test_each_requires_counting_and_stops_when_no_rows_arrive(self):
        for script in self.each():
            self.shop.counting = False
            self.assertEqual(self.run_it(script), 5, self.said)
            self.assertEqual(self.shop.sent, [])
            self.new_folder()
            self.shop.pay = lambda *_: None
            self.assertEqual(self.run_it(script), 5)
            self.assertIn("gained no rows", self.said)

    def test_each_rejects_another_model(self):
        for script in self.each():
            self.shop.answering = "other/model"
            self.assertEqual(self.run_it(script), 5, self.said)
            self.assertIn("other/model answered instead of " + HAIKU, self.said)

    def test_each_rejects_another_model_behind_the_same_name(self):
        for script in self.each():
            say = self.shop.reported = "claude-other-1"
            self.assertEqual(self.run_it(script), 5, self.said)
            self.assertIn(f"the provider says that '{say}' answered, not {HAIKU}", self.said)

    def test_each_stops_at_the_budget_before_the_first_message(self):
        for script in self.each():
            self.shop.pay(14_495_000_000)
            self.assertEqual(self.run_it(script), 3, self.said)             # US$10, which nobody was told of
            self.assertEqual(self.run_it(script, resume=True), 4, self.said)
            self.assertEqual(self.shop.sent, [])

    def test_each_stops_at_a_step_and_goes_on_only_with_resume(self):
        for script in self.each():
            if script == "load":
                continue
            self.new_folder(spend_name="s.test.sqlite3")
            self.shop.price_nanos, much = 2_600_000_000, {"budget": "1000", "dry_run": True}
            self.assertEqual(self.run_it(script, **much), 3, self.said)
            self.assertIn("turns done", self.said)
            sent, self.shop.price_nanos = len(self.shop.sent), 1_000
            self.assertEqual(self.run_it(script, **much), 2)
            self.assertEqual(len(self.shop.sent), sent)
            self.assertEqual(self.run_it(script, **much, resume=True), 0, self.said)
            self.assertEqual(len(self.shop.sent), 2 * sent)     # the other conversation, and only that

    def test_a_load_run_must_fit_before_the_next_step(self):
        self.shop.pay(4_980_000_000)                            # three turns could cost 0.0279
        self.assertEqual(self.run_it("load"), 4)
        self.assertIn("US$5", self.said)
        self.assertEqual(self.shop.sent, [])

    def test_a_killed_probe_begins_its_trial_anew_and_the_money_is_not_forgotten(self):
        self.new_folder(spend_name="s.test.sqlite3")
        self.shop.price_nanos = 1_400_000_000                   # two calls a turn: the second turn passes US$5
        end = paid_run.Money.end

        def die(*_args, **_more):
            raise fake.Killed
        with mock.patch.object(paid_run.Money, "end", die), self.assertRaises(fake.Killed):
            self.run_it("routing", budget="100", dry_run=True)
        self.assertEqual(self.run_it("routing", budget="100", dry_run=True, resume=True), 3, self.said)
        self.assertEqual({who for who, _ in self.shop.sent}, {self.shop.sent[0][0]})
        self.assertIs(paid_run.Money.end, end)

    def test_a_model_of_this_machine_needs_no_budget_and_must_cost_nothing(self):
        for script in self.each():
            self.shop.chosen = self.shop.answering = "lmstudio/x"
            pay, self.shop.pay = self.shop.pay, lambda *_: None
            options = {"expect_model": "lmstudio/x", "budget": None, "local_model": True}
            self.assertEqual(self.run_it(script, **options), 0, self.said)
            for cost in (7, None):                              # None: a call of unknown cost adds nothing to the total
                (self.folder / "out.jsonl").unlink(missing_ok=True)
                self.shop.pay = lambda _cost, tokens, cost=cost: pay(cost, tokens)
                sent = len(self.shop.sent)
                self.assertEqual(self.run_it(script, **options), 5, self.said)
                self.assertIn("no model of this machine", self.said)
                if script == "load":                            # one visitor goes first
                    self.assertEqual(len(self.shop.sent), sent + 1)

    def test_no_script_plays_in_the_owners_demo(self):
        for script in self.each():
            for options in ({"ws": "demo"}, {"graph_port": 6379}, {"env": {"FALKORDB_PORT": "6379"}, "graph_port": None},
                            {"env": {"FALKORCHAT_WS_ID": "demo"}, "ws": None}):
                for paid in ({}, {"dry_run": True}, {"local_model": True, "budget": None}):
                    if script == "load" and "local_model" in paid:
                        continue
                    self.assertEqual(self.run_it(script, **options, **paid), 2, (options, paid))
                    self.assertIn("the owner's demo", self.said)
            self.assertEqual(self.shop.visitors, {})

    def test_a_model_with_a_price_is_no_model_of_this_machine(self):
        for script in self.each():
            self.assertEqual(self.run_it(script, local_model=True, budget=None), 2, self.said)
            self.assertIn("has a price", self.said)
            self.assertEqual(self.shop.visitors, {})

    def test_the_server_of_the_record_must_answer_at_the_address(self):
        for script in self.each():
            for local in ({}, {"local_model": True, "budget": None, "expect_model": "lmstudio/x"}):
                self.shop.chosen = local.get("expect_model", HAIKU)
                self.elsewhere = True
                self.assertEqual(self.run_it(script, base_url="http://127.0.0.1:8123", **local), 2, self.said)
                self.assertEqual(self.asked, [(os.getpid(), "http://127.0.0.1:8123")])
                self.assertEqual(self.shop.visitors, {})

    def test_a_model_of_this_machine_needs_the_turn_record_of_the_server(self):
        for script in self.each():
            self.shop.chosen = self.shop.answering = "lmstudio/x"
            self.shop.pay = lambda *_: None
            options = {"expect_model": "lmstudio/x", "budget": None, "record": None, "local_model": True}
            self.assertEqual(self.run_it(script, **options), 0 if script == "load" else 2, self.said)
            if script != "load":
                self.assertIn("no turn record", self.said)
            options |= {"record": self.shop.record, "resume": True,
                        "env": {"FALKORCHAT_SPEND_DB": str(self.folder / "x.sqlite3")}}
            self.assertEqual(self.run_it(script, **options), 2, self.said)
            self.assertIn("another spending record", self.said)

    def test_a_visitor_who_is_not_in_the_workspace_ends_the_run_before_any_message(self):
        for script in self.each():
            self.shop.thread = lambda _visitor: None
            self.assertEqual(self.run_it(script), 5, self.said)
            self.assertIn("another database or workspace", self.said)
            self.assertEqual(self.shop.sent, [])

    def test_the_start_says_where_it_plays_and_what_the_record_has(self):
        for script in self.each():
            self.shop.pay(2_000_000_000)
            self.assertEqual(self.run_it(script, base_url="http://127.0.0.1:8123"), 0, self.said)
            for words in ("ws:x", "127.0.0.1:1,", "http://127.0.0.1:8123", str(self.shop.spend_path), "US$2.00"):
                self.assertIn(words, self.said)

    def test_a_budget_over_15_is_refused(self):
        for script in self.each():
            for much in ("15.01", "1450"):
                self.assertEqual(self.run_it(script, budget=much), 2, self.said)
                self.assertIn("US$15", self.said)
            self.assertEqual(self.shop.visitors, {})
            self.assertEqual(self.run_it(script, budget="15"), 0, self.said)

    def test_a_cause_is_repeated_at_the_end(self):
        self.shop.answering = "other/model"
        self.assertEqual(self.run_it("routing"), 5)
        self.shop.answering = HAIKU
        self.assertEqual(self.run_it("routing", resume=True, cause="wrong setting"), 0, self.said)
        self.assertIn("cause given: wrong setting", self.said)

    def test_each_goes_on_with_a_cause_after_its_calls_were_not_counted(self):
        for script in self.each():
            pay, self.shop.pay = self.shop.pay, lambda *_: None
            self.assertEqual(self.run_it(script), 5, self.said)
            self.shop.pay = pay
            self.assertEqual(self.run_it(script, resume=True), 2, self.said)
            self.assertIn("gained no rows", self.said)
            self.assertEqual(self.run_it(script, resume=True, cause="the disk was full"), 0, self.said)
            self.assertRegex(self.said, r"cause given: the disk was full \(for: .*gained no rows")
            self.assertRegex(self.said, "accepted: .*its cost was not checked")


class DemoTests(unittest.TestCase):
    """The two uses of load_demo.py against the owner's demo, by hand and on a model that is free."""

    setUp, new_folder, address, run_it = (
        LiveScriptTests.setUp, LiveScriptTests.new_folder, LiveScriptTests.address, LiveScriptTests.run_it)

    def free(self):
        self.shop.chosen = self.shop.answering = "lmstudio/x"
        self.pay, self.shop.pay = self.shop.pay, lambda *_: None

    def stub(self, *more, **options):
        main, argv, *rest = SCRIPTS_RUN["load"]
        with mock.patch.dict(SCRIPTS_RUN, load=(main, ["stub", "--participants", "3", "--turns", "1"], *rest)):
            return self.run_it("load", *more, **{"record": None, "ws": None, "graph_port": None, "expect_model": None,
                                                 "budget": None, **options})

    def test_the_load_sweep_on_a_model_of_this_machine(self):
        self.free()
        self.assertEqual(self.run_it("load", ws="demo", graph_port=6379, record=None, budget=None, local_model=True,
                                     expect_model="lmstudio/x"), 0, self.said)

    def test_on_a_free_model_too_the_visitor_must_be_in_the_workspace(self):
        self.free()
        self.shop.thread = lambda _visitor: None
        self.assertEqual(self.run_it("load", ws="demo", graph_port=6379, record=None, budget=None, local_model=True,
                                     expect_model="lmstudio/x"), 5, self.said)
        self.assertIn("another database or workspace", self.said)
        self.assertEqual(self.shop.sent, [])

    def test_the_stub_run_needs_no_new_argument(self):
        self.free()
        self.assertEqual(self.stub(), 0, self.said)
        report = json.loads((self.folder / "out.jsonl").read_text())
        self.assertEqual((report["participants_joined"], report["turns_completed"]), (3, 3))

    def test_the_stub_run_never_calls_a_paid_model(self):
        self.assertEqual(self.stub(), 2, self.said)
        self.assertIn("has a price", self.said)
        self.shop.chosen = None
        self.assertEqual(self.stub(), 2, self.said)
        self.assertIn("not chosen", self.said)
        self.assertEqual(self.shop.visitors, {})
        self.shop.chosen = "lmstudio/x"                         # the record grows all the same
        self.assertEqual(self.stub(), 5, self.said)
        self.assertEqual(len(self.shop.sent), 1)                # the first visitor alone found it out

    def test_a_model_elsewhere_whose_price_is_not_known_is_refused(self):
        self.free()                                             # its spending would not be seen here
        for model in ("remote/x", "remote/lmstudio/x", "lmstudio-not/x"):
            self.shop.chosen = self.shop.answering = model
            for code in (self.stub(), self.run_it("load", ws="demo", graph_port=6379, record=None, budget=None,
                                                  local_model=True, expect_model=model)):
                self.assertEqual(code, 2, self.said)
            self.assertIn(f"{model} has no known price", self.said)
        self.assertEqual(self.shop.visitors, {})

    def test_a_server_with_a_test_record_cannot_call_a_paid_model(self):
        self.new_folder(spend_name="s.test.sqlite3")
        self.assertEqual(self.stub(record=self.shop.record), 0, self.said)
        self.elsewhere = True
        (self.folder / "out.jsonl").unlink()
        self.assertEqual(self.stub(record=self.shop.record), 2, self.said)

    def test_a_server_with_the_real_record_is_looked_at_like_one_without(self):
        self.assertEqual(self.stub(record=self.shop.record), 2, self.said)
        self.assertIn("has a price", self.said)
        self.assertEqual(self.shop.visitors, {})

    def test_the_stub_run_reads_the_workspace_it_was_given(self):
        self.free()
        seen = []

        def graph(host, port, workspace):
            seen.append((host, port, workspace))
            return self.shop
        for options, right in (({}, ("127.0.0.1", 6379, "demo")),
                               ({"ws": "y", "redis_host": "h", "redis_port": 6397}, ("h", 6397, "y"))):
            with mock.patch.object(live_run, "Graph", graph):
                self.assertEqual(self.stub(graph=None, **options), 0, self.said)
            self.assertEqual(seen.pop(), right)


if __name__ == "__main__":
    unittest.main()
