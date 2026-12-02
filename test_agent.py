"""Offline tests: the REAL loop driven by a scripted model. No network, no model weights.

    python -m unittest -v test_agent
"""
import json
import pathlib
import tempfile
import unittest
from unittest import mock

import loop
import tasks as T
from evaluate import percentile_nearest_rank, summarize
from loop import ModelReply, run_attempt
from models import ScriptedModel
from records import append_record, describe_trace, read_records, validate_record
from tools import GET_SPEC, NoticeStore, Tool, ToolError, build_registry, validate_arguments

CORPUS = pathlib.Path(__file__).parent / "corpus"
NOTICE_042 = "Office of the Registrar\nNotice\nDate: 1 May 2026\n\nPay fees by 30 June 2026."


def call(name, **args):
    return json.dumps({"type": "tool_call", "name": name, "arguments": args})


def final(**answer):
    return json.dumps({"type": "final", "answer": answer})


class FakeLookup:
    """Fake get_notice handler. Records every execution; raises per `script` (exception or text)."""

    def __init__(self, *outcomes):
        self.outcomes, self.executions = list(outcomes), []

    def __call__(self, notice_id):
        self.executions.append({"notice_id": notice_id})
        out = self.outcomes[len(self.executions) - 1]
        if isinstance(out, Exception):
            raise out
        return {"id": notice_id, "text": out}


def attempt(model, lookup, max_steps=8, prices=None):
    return run_attempt(task_id="T", run_id="R", prompt="What is the deadline in N-042?", model=model,
                       tools={"get_notice": Tool(GET_SPEC, lookup)}, max_steps=max_steps, prices=prices)


# ===================================================================== required test cases
class RequiredCases(unittest.TestCase):
    def test_malformed_reply_missing_required_argument(self):
        model = ScriptedModel([call("get_notice")])                       # notice_id missing
        lookup = FakeLookup("never used")
        rec = attempt(model, lookup)
        self.assertEqual(rec["status"], "malformed_reply")
        self.assertEqual(lookup.executions, [], "handler must never run for an invalid call")
        self.assertEqual(rec["tool_calls"], 0)
        self.assertEqual(rec["steps"], 1)
        self.assertIn("missing required argument 'notice_id'", rec["error"])
        self.assertEqual(validate_record(rec), [])

    def observation_of(self, message):
        try:
            return json.loads(message["content"])["observation"]
        except (ValueError, KeyError, TypeError):
            self.fail(f"message is not an observation: {message['content']!r}")

    def check_observations_forwarded(self, model, lookup):
        """Inspect what the model was actually sent, not just the final status."""
        self.assertEqual(len(model.requests), 3)
        first_obs = model.requests[1][-1]                                 # last message of 2nd request
        self.assertEqual(first_obs["role"], "user")
        obs1 = self.observation_of(first_obs)
        self.assertEqual((obs1["call_id"], obs1["tool"], obs1["ok"]), ("call_1", "get_notice", False))
        self.assertEqual(obs1["error"]["code"], "timeout")
        obs2 = self.observation_of(model.requests[2][-1])
        self.assertEqual((obs2["call_id"], obs2["ok"]), ("call_2", True))
        self.assertEqual(obs2["result"]["text"], NOTICE_042)
        # earlier snapshots are not rewritten by later conversation changes
        self.assertEqual(len(model.requests[1]), 4)
        self.assertEqual(len(model.requests[2]), 6)

    def test_tool_exception_is_forwarded_then_recovers(self):
        model = ScriptedModel([call("get_notice", notice_id="N-042"),
                               call("get_notice", notice_id="N-042"),
                               final(deadline="2026-06-30")])
        lookup = FakeLookup(TimeoutError("backend timed out"), NOTICE_042)
        rec = attempt(model, lookup)
        self.assertEqual(rec["status"], "completed")
        self.assertEqual(rec["final_answer"], {"deadline": "2026-06-30"})
        self.assertEqual((rec["steps"], rec["tool_calls"]), (3, 2))
        self.assertEqual(lookup.executions, [{"notice_id": "N-042"}, {"notice_id": "N-042"}])
        self.check_observations_forwarded(model, lookup)
        self.assertEqual(validate_record(rec), [])

    def test_exception_test_fails_if_loop_stops_forwarding_observations(self):
        """Mutation check: a loop that drops observations must be caught by the assertions above."""
        model = ScriptedModel([call("get_notice", notice_id="N-042"),
                               call("get_notice", notice_id="N-042"), final(deadline="2026-06-30")])
        lookup = FakeLookup(TimeoutError("x"), NOTICE_042)
        with mock.patch("loop._observation_message", lambda obs: {"role": "user", "content": "(dropped)"}):
            rec = attempt(model, lookup)
        self.assertEqual(rec["status"], "completed")                      # the fake model still 'succeeds' ...
        with self.assertRaises(AssertionError):                           # ... but the request inspection fails
            self.check_observations_forwarded(model, lookup)

    def test_step_cap(self):
        model = ScriptedModel([call("get_notice", notice_id="N-042"), call("get_notice", notice_id="N-042"),
                               final(deadline="2026-06-30")])
        lookup = FakeLookup(NOTICE_042, NOTICE_042)
        rec = attempt(model, lookup, max_steps=2)
        self.assertEqual(rec["status"], "step_limit")
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(rec["steps"], 2)
        self.assertEqual(model.unused, 1, "the scripted final reply must stay unused")
        self.assertIsNone(rec["final_answer"])
        self.assertEqual(len(lookup.executions), 2)
        self.assertEqual(validate_record(rec), [])


# ===================================================================== more loop behaviour
class LoopBehaviour(unittest.TestCase):
    def malformed(self, reply, needle):
        lookup = FakeLookup(NOTICE_042)
        rec = attempt(ScriptedModel([reply]), lookup)
        self.assertEqual(rec["status"], "malformed_reply")
        self.assertIn(needle, rec["error"])
        self.assertEqual(lookup.executions, [])
        self.assertEqual(validate_record(rec), [])

    def test_unregistered_tool(self):
        self.malformed(call("delete_notice", notice_id="N-042"), "unknown_tool")

    def test_invalid_json(self):
        self.malformed("```json\n{}\n```", "invalid_json")

    def test_wrong_argument_type(self):
        self.malformed(call("get_notice", notice_id=42), "must be a string")

    def test_unknown_argument(self):
        self.malformed(call("get_notice", notice_id="N-042", verbose=True), "unknown argument")

    def test_unexpected_key_in_tool_call(self):
        self.malformed(json.dumps({"type": "tool_call", "name": "get_notice",
                                   "arguments": {"notice_id": "1"}, "answer": {}}), "unexpected_keys")

    def test_invalid_final_answer(self):
        self.malformed(final(deadline="27 December 2026"), "ISO date")
        self.malformed(final(colour="red"), "unknown answer field")
        self.malformed(json.dumps({"type": "final"}), "non-empty JSON object")

    def test_final_answer_on_first_request_counts_one_step(self):
        rec = attempt(ScriptedModel([final(deadline=None)]), FakeLookup())
        self.assertEqual((rec["status"], rec["steps"], rec["tool_calls"]), ("completed", 1, 0))

    def test_not_found_becomes_structured_observation_and_agent_recovers(self):
        store = NoticeStore.from_corpus(CORPUS)
        model = ScriptedModel([call("get_notice", notice_id="099"), final(found=False)])
        rec = run_attempt(task_id="T", run_id="R", prompt="q", model=model, tools=build_registry(store))
        obs = json.loads(model.requests[1][-1]["content"])["observation"]
        self.assertFalse(obs["ok"])
        self.assertEqual(obs["error"]["code"], "not_found")
        self.assertEqual(rec["status"], "completed")

    def test_unexpected_tool_exception_is_recorded_not_raised(self):
        rec = attempt(ScriptedModel([call("get_notice", notice_id="x")]), FakeLookup(ValueError("boom")))
        self.assertEqual(rec["status"], "internal_error")
        self.assertIn("boom", rec["error"])
        self.assertEqual(validate_record(rec), [])

    def test_model_failure_is_recorded(self):
        def broken(messages):
            raise ConnectionError("server unreachable")
        rec = attempt(broken, FakeLookup())
        self.assertEqual(rec["status"], "model_error")
        self.assertEqual(rec["steps"], 1)
        self.assertEqual(validate_record(rec), [])

    def test_conversations_are_independent(self):
        m1, m2 = ScriptedModel([final(deadline=None)]), ScriptedModel([final(deadline=None)])
        attempt(m1, FakeLookup()), attempt(m2, FakeLookup())
        self.assertEqual(len(m1.requests[0]), 2)
        self.assertEqual(m1.requests[0], m2.requests[0])


# ===================================================================== records, tokens, cost
class RecordsAndUsage(unittest.TestCase):
    PRICES = {"input_per_mtok": 1.0, "output_per_mtok": 2.0}

    def test_tokens_and_cost_are_summed(self):
        model = ScriptedModel([ModelReply(call("get_notice", notice_id="a"), 100, 10),
                               ModelReply(final(deadline=None), 200, 5)])
        rec = attempt(model, FakeLookup(NOTICE_042), prices=self.PRICES)
        self.assertEqual(rec["tokens"], {"input": 300, "output": 15})
        self.assertAlmostEqual(rec["cost_usd"], (300 * 1.0 + 15 * 2.0) / 1e6)

    def test_missing_usage_gives_null_not_a_partial_sum(self):
        model = ScriptedModel([ModelReply(call("get_notice", notice_id="a"), 100, 10),
                               ModelReply(final(deadline=None))])             # no usage on 2nd request
        rec = attempt(model, FakeLookup(NOTICE_042), prices=self.PRICES)
        self.assertEqual(rec["tokens"], {"input": None, "output": None})
        self.assertIsNone(rec["cost_usd"])
        self.assertEqual(validate_record(rec), [])

    def test_jsonl_line_reconstructs_the_run(self):
        model = ScriptedModel([call("get_notice", notice_id="N-042"), call("get_notice", notice_id="N-042"),
                               final(deadline="2026-06-30")])
        rec = attempt(model, FakeLookup(TimeoutError("t"), NOTICE_042))
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "runs.jsonl"
            append_record(path, rec)
            append_record(path, rec)
            lines = path.read_text().splitlines()
            self.assertEqual(len(lines), 2)
            back = json.loads(lines[0])
        self.assertEqual(validate_record(back), [])
        self.assertEqual([e["tool_call"]["call_id"] for e in back["trace"] if "tool_call" in e], ["call_1", "call_2"])
        self.assertEqual(back["trace"][0]["observation"]["error"]["code"], "timeout")
        self.assertTrue(back["trace"][1]["observation"]["ok"])
        self.assertIn("final", describe_trace(back))
        self.assertGreaterEqual(back["wall_clock_ms"], 0)

    def test_invalid_record_is_rejected_by_the_writer(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                append_record(pathlib.Path(d) / "x.jsonl", {"task_id": "T"})


# ===================================================================== tools
class Tools(unittest.TestCase):
    def setUp(self):
        self.store = NoticeStore.from_corpus(CORPUS)

    def test_search_is_bounded_and_predictable(self):
        r = self.store.search_notices("research ethics")
        self.assertEqual([m["id"] for m in r["matches"]], ["016", "040"])
        self.assertEqual(set(r["matches"][0]), {"id", "title"})
        r = self.store.search_notices("students", limit=3)
        self.assertEqual((r["returned"], len(r["matches"])), (3, 3))
        self.assertGreater(r["total_matches"], 3)
        with self.assertRaises(ToolError) as cm:
            self.store.search_notices("the of")
        self.assertEqual(cm.exception.code, "empty_query")

    def test_list_filters_and_is_bounded(self):
        r = self.store.list_notices(2, "exam_schedule")
        self.assertEqual([n["id"] for n in r["notices"]], ["001", "009"])
        self.assertEqual(r["total"], 7)
        self.assertEqual(self.store.list_notices(50)["returned"], 50)
        with self.assertRaises(ToolError) as cm:
            self.store.list_notices(5, "nonsense")
        self.assertEqual(cm.exception.code, "unknown_category")

    def test_get_and_missing(self):
        self.assertIn("tuition", self.store.get_notice("004")["text"])
        with self.assertRaises(ToolError) as cm:
            self.store.get_notice("099")
        self.assertEqual(cm.exception.code, "not_found")

    def test_argument_validation(self):
        reg = build_registry(self.store)
        v = lambda n, a: validate_arguments(reg[n].spec, a)
        self.assertEqual(v("search_notices", {"query": "x"}), [])
        self.assertTrue(v("search_notices", {"query": "x", "limit": 21}))
        self.assertTrue(v("search_notices", {"query": "x", "limit": True}))
        self.assertTrue(v("list_notices", {}))                            # limit is required
        self.assertTrue(v("get_notice", {"notice_id": " "}))
        self.assertTrue(v("get_notice", "004"))


# ===================================================================== tasks, graders, metrics
class TasksAndGraders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = T.build_tasks(CORPUS)
        cls.by_id = {t.id: t for t in cls.tasks}

    def rec(self, task_id, answer, status="completed"):
        return {"status": status, "final_answer": answer, "steps": 2, "error": None, "task_id": task_id}

    def test_twenty_unique_tasks_cover_all_tools_and_kinds(self):
        self.assertEqual(len(self.tasks), 20)
        self.assertEqual({k for t in self.tasks for k in t.tools}, {"search_notices", "get_notice", "list_notices"})
        self.assertTrue({"direct_lookup", "search", "deadline_multi_date", "deadline_absent", "list", "missing",
                         "recovery"} <= {t.kind for t in self.tasks})

    def test_expected_answers_are_not_in_prompts(self):
        for t in self.tasks:
            for v in t.expected.values():
                for s in (v if isinstance(v, list) else [v]):
                    if isinstance(s, str):
                        self.assertNotIn(s, t.prompt, t.id)

    def test_search_and_list_tasks_are_solvable_through_the_tools(self):
        for t in self.tasks:
            if t.kind not in ("search", "list"):
                continue
            store = T.make_fixture("clean", CORPUS)
            for name, args in t.plan:
                result = getattr(store, name)(**args)
            if t.kind == "search":
                self.assertEqual({m["id"] for m in result["matches"]}, set(t.expected["notice_ids"]), t.id)
            if t.kind == "list":
                self.assertEqual([n["id"] for n in result["notices"]], t.expected["notice_ids"], t.id)

    def test_fixture_is_fresh_per_trial_and_flaky_fault_resets(self):
        a, b = T.make_fixture("flaky_first_get", CORPUS), T.make_fixture("flaky_first_get", CORPUS)
        for store in (a, b):                                              # the fault fires once PER instance
            with self.assertRaises(TimeoutError):
                store.get_notice("001")
            self.assertIn("text", store.get_notice("001"))
        self.assertIsNot(a, b)
        self.assertEqual(T.make_fixture("clean", CORPUS).calls, [])

    def test_grader_deadline_vs_issue_date(self):
        t = self.by_id["T03"]
        ok, why = T.grade(t, self.rec("T03", {"deadline": t.expected["deadline"]}))
        self.assertTrue(ok)
        issue = t.distractors[0][1]
        ok, why = T.grade(t, self.rec("T03", {"deadline": issue}))
        self.assertFalse(ok)
        self.assertTrue(why.startswith("wrong_deadline:"))
        self.assertIn("issue date", why)

    def test_grader_absent_deadline(self):
        t = self.by_id["T06"]
        self.assertTrue(T.grade(t, self.rec("T06", {"deadline": None}))[0])
        self.assertTrue(T.grade(t, self.rec("T06", {"deadline": "2026-01-01"}))[1].startswith("hallucinated_deadline"))
        self.assertTrue(T.grade(t, self.rec("T06", {"found": True}))[1].startswith("missing_field"))

    def test_grader_sets_lists_missing_and_status(self):
        t13, t17, t19 = self.by_id["T13"], self.by_id["T17"], self.by_id["T19"]
        self.assertTrue(T.grade(t13, self.rec("T13", {"notice_ids": ["040", "016"]}))[0])
        self.assertIn("missing ['040']", T.grade(t13, self.rec("T13", {"notice_ids": ["016"]}))[1])
        self.assertFalse(T.grade(t17, self.rec("T17", {"notice_ids": list(reversed(t17.expected["notice_ids"]))}))[0])
        self.assertTrue(T.grade(t19, self.rec("T19", {"found": False}))[0])
        self.assertFalse(T.grade(t19, self.rec("T19", {"deadline": None}))[0])
        ok, why = T.grade(t13, self.rec("T13", None, status="step_limit"))
        self.assertTrue((not ok) and why.startswith("step_limit:"))

    def test_metrics_follow_the_definition(self):
        two = self.tasks[:2]
        recs = []
        for tid, outcomes in (("T01", [True, False, True]), ("T02", [False, False, False])):
            for i, p in enumerate(outcomes):
                recs.append({"task_id": tid, "trial": i + 1, "status": "completed", "steps": 2, "tool_calls": 1,
                             "wall_clock_ms": 100 * (i + 1), "cost_usd": None, "tokens": {"input": None, "output": None},
                             "grade": {"passed": p, "reason": "ok: x" if p else "wrong_deadline: y"}})
        s = summarize(recs, two, 3)
        self.assertEqual(s["pass@3"], 0.5)                                # T01 has a pass
        self.assertEqual(s["pass^3"], 0.0)                                # nobody passes all three
        self.assertAlmostEqual(s["per_trial_pass_rate"], 2 / 6)
        self.assertEqual(s["failure_reasons"], {"wrong_deadline": 4})
        self.assertEqual(s["elapsed_ms"]["median"], 200)
        self.assertEqual(s["cost_usd"]["attempts_unpriced"], 6)

    def test_percentile_nearest_rank(self):
        self.assertEqual(percentile_nearest_rank(list(range(1, 101)), 95), 95)
        self.assertEqual(percentile_nearest_rank([5], 95), 5)


if __name__ == "__main__":
    unittest.main()
