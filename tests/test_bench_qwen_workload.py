import json
from pathlib import Path
import sys
import unittest
from time import perf_counter


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bench_qwen_api import ChatStream
from bench_qwen_workload import decision_ledger, samples, validate_budget, validate_delivery


def event(**fields):
    return "data: " + json.dumps(fields)


class StreamTests(unittest.TestCase):
    def test_counts_reasoning_budget_and_sse_pause(self):
        stream = ChatStream()
        start = perf_counter()
        stream.feed(event(choices=[{"delta": {"role": "assistant"}}]), start + .01)
        stream.feed(event(choices=[{"delta": {"reasoning": "analysis"}}]), start + .20)
        stream.feed(event(choices=[{"delta": {"content": "answer"}, "finish_reason": "length"}]), start + .25)
        stream.feed(event(usage={"prompt_tokens": 40, "completion_tokens": 11,
                                "completion_tokens_details": {"reasoning_tokens": 8}}))
        stream.feed("data: [DONE]")
        row = stream.stats(start)
        self.assertEqual(stream.answer, "answer")
        self.assertEqual((row["reasoning_tokens"], row["answer_tokens"]), (8, 3))
        self.assertEqual((row["ttft_s"], row["tpot_ms"], row["sse_gap_max_ms"]), (.2, 5, 50))
        self.assertEqual((row["finish_reason"], row["done"]), ("length", True))

    def test_tool_arguments_are_joined_across_chunks(self):
        stream = ChatStream()
        stream.feed(event(choices=[{"delta": {"tool_calls": [{"id": "call_1", "index": 0,
            "function": {"name": "fixture_check", "arguments": '{"file":'}}]}}]))
        stream.feed(event(choices=[{"delta": {"tool_calls": [{"index": 0,
            "function": {"arguments": '"test.py"}'}}]}, "finish_reason": "tool_calls"}]))
        call = stream.calls[0]
        self.assertEqual(call["id"], "call_1")
        self.assertEqual(call["function"]["name"], "fixture_check")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"file": "test.py"})


class WorkloadTests(unittest.TestCase):
    def test_full_window_and_separate_worker_cap(self):
        validate_budget(245760, 16384, 262144, 16384)
        validate_budget(8192, 32768, 262144, 32768)
        with self.assertRaises(ValueError):
            validate_budget(245761, 16384, 262144, 16384)
        with self.assertRaises(ValueError):
            validate_budget(196608, 16384, 262144, 8192)
        with self.assertRaises(ValueError):
            validate_budget(8192, 32768, 262144, 16384)

    def test_small_samples_have_observed_values_without_p95(self):
        self.assertEqual(samples([13]), {"n": 1, "min": 13, "max": 13})
        self.assertEqual(samples([15, 25]), {"n": 2, "min": 15, "max": 25, "p50": 20})
        self.assertEqual(samples(list(range(20)))["p95"], 18.05)

    def test_validates_full_code_and_reference_evidence(self):
        task = {"sections": ["Design"], "functions": ["load_records"]}
        answer = '## Design\n```python\ndef load_records():\n    return []\n```\nDELIVERY_COMPLETE'
        self.assertTrue(validate_delivery(answer, task, True)["complete"])
        self.assertFalse(validate_delivery(answer, task, False)["complete"])
        broken = validate_delivery(answer.replace("def load_records():", "def load_records("), task, True)
        self.assertEqual(broken["invalid_code_blocks"], 1)
        self.assertFalse(broken["complete"])

    def test_report_cannot_pass_with_incorrect_ledger_decision(self):
        _, expected = decision_ledger(7, 99)
        task = {"sections": ["Decision Ledger"]}
        answer = "## Decision Ledger\n" + "\n".join(f"{key}: {value}" for key, value in expected.items())
        checked = validate_delivery(answer + "\nDELIVERY_COMPLETE", task, True, expected)
        self.assertEqual(checked["decision_cases_correct"], 7)
        self.assertTrue(checked["complete"])
        checked = validate_delivery(answer.replace("CASE-001:", "ARCHIVE-001:") + "\nDELIVERY_COMPLETE",
                                     task, True, expected)
        self.assertEqual(checked["decision_cases_found"], 6)
        self.assertFalse(checked["complete"])


if __name__ == "__main__":
    unittest.main()
