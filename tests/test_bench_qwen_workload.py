import json
from pathlib import Path
import sys
import unittest
from time import perf_counter
from unittest.mock import patch

import httpx


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bench_qwen_api import ChatStream, common_gauges, parse_metrics, request
from bench_qwen_dsh import summarize_turns
from bench_qwen_workload import decision_ledger, samples, validate_budget, validate_delivery


def event(**fields):
    return "data: " + json.dumps(fields)


class StreamTests(unittest.TestCase):
    def test_sglang_metrics_keep_native_names_and_missing_gauges(self):
        values, _ = parse_metrics(
            'sglang:num_running_reqs{model_name="qwen"} 2\n'
            'sglang:mamba_usage{model_name="qwen"} 0.5\n'
            'sglang:num_retracted_requests_total{model_name="qwen"} 1'
        )
        self.assertEqual(common_gauges(values), {"num_requests_running": 2})
        self.assertEqual(values["sglang:num_retracted_requests_total"], 1)

    def test_sglang_usage_reports_reasoning_at_top_level(self):
        stream = ChatStream()
        stream.feed(event(usage={"prompt_tokens": 31, "completion_tokens": 12, "reasoning_tokens": 5}))
        self.assertEqual(stream.stats(perf_counter() - 1)["answer_tokens"], 7)

    def test_sglang_speculative_metrics_chunk_is_not_a_generated_chunk(self):
        stream = ChatStream()
        details = {"spec_num_proposed_drafts": 12, "spec_num_correct_drafts": 5, "spec_verify_ct": 4}
        stream.feed(event(choices=[], sglext={"spec_tokens_details": details}))
        stats = stream.stats(perf_counter() - 1)
        self.assertEqual(stats["sglang_speculative"], details)
        self.assertEqual(stats["sse_chunks"], 0)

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

    def test_natural_delivery_records_checks_without_serializing_text(self):
        answer = '{"route":"123"}\n## Design\nDELIVERY_COMPLETE'
        sse = "\n\n".join([
            event(choices=[{"delta": {"content": answer}, "finish_reason": "stop"}]),
            event(usage={"prompt_tokens": 1000, "completion_tokens": 12}),
            "data: [DONE]",
        ])
        client = httpx.Client(
            base_url="http://127.0.0.1", transport=httpx.MockTransport(lambda _: httpx.Response(200, text=sse)),
        )
        with patch("bench_qwen_api.api_client", return_value=client):
            row = request({"engine": {"served-model-name": ["test-model"]}}, ([], {"route": "wrong"}, "salt"),
                          quality_check=lambda content, evidence: validate_delivery(content, {"sections": ["Design"]}, evidence))
        self.assertFalse(row["quality"]["complete"])
        self.assertEqual((row["output"], row["finish_reason"]), (12, "stop"))
        self.assertNotIn("DELIVERY_COMPLETE", json.dumps(row))
        self.assertNotIn("answer", row)

    def test_same_token_id_payload_and_content_chunk_hook(self):
        observed = []
        sse = "\n\n".join([
            event(choices=[{"text": "{\"route\":\"123\"}"}]),
            event(choices=[{"text": "", "finish_reason": "length"}]),
            event(usage={"prompt_tokens": 2, "completion_tokens": 12}),
            "data: [DONE]",
        ])

        def respond(req):
            self.assertEqual(req.url.path, "/v1/completions")
            payload = json.loads(req.content)
            self.assertEqual((payload["prompt"], payload["seed"], payload["cache_salt"]), ([9, 4], 1947, "salt"))
            self.assertNotIn("messages", payload)
            return httpx.Response(200, text=sse)

        client = httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(respond))
        with patch("bench_qwen_api.api_client", return_value=client):
            row = request({"engine": {"served-model-name": ["test-model"]}}, ([], {"route": "123"}, "salt"),
                          prompt_token_ids=[9, 4], sampling_seed=1947, on_chunk=observed.append)
        self.assertEqual(observed, [1])
        self.assertEqual((row["done"], row["evidence"], row["input"], row["output"]), (True, True, 2, 12))


class WorkloadTests(unittest.TestCase):
    def test_turn_summary_counts_all_requests_and_reports_usage_coverage(self):
        turns = [{"turn": 1, "final_output_tokens": 4}, {"turn": 2, "final_output_tokens": None}]
        requests = [
            {"turn": 1, "usage_reported": True, "input": 80, "output": 5, "cached": 10},
            {"turn": 1, "usage_reported": True, "input": 100, "output": 4, "cached": 75},
            {"turn": 1, "usage_reported": False, "input": None, "output": None, "cached": 0},
        ]
        first, second = summarize_turns(turns, requests)
        self.assertEqual((first["model_requests"], first["usage_samples"], first["output_tokens"]), (3, 2, 9))
        self.assertEqual((first["final_output_tokens"], first["peak_input_tokens"], first["cached_input_tokens"]),
                         (4, 100, 85))
        self.assertEqual(second["model_requests"], 0)
        self.assertIsNone(second["output_tokens"])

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
