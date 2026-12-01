from pathlib import Path
import signal
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bench_qwen_profiling import paired_summary, profiling_config, valid
from bench_qwen_engines import stop_direct


class ProfilingBenchmarkTests(unittest.TestCase):
    def test_matches_actual_prompt_digest_and_ignores_failed_measurements(self):
        def sample(backend, seed, digest, tpot, passed=True):
            return {"experiment_id": "decode-benchmark", "profile": "tp4", "targets": [8192],
                    "output_budgets": [2048], "backend": backend, "seed": seed,
                    "input_token_sha256": digest, "pass": passed,
                    "requests": [dict(ttft_s=2, tpot_ms=tpot, decode_tokens_s=1000 / tpot,
                                      elapsed_s=22, sse_gap_p95_ms=11)]}

        rows = [sample("vllm", 1, "same", 10), sample("sglang", 1, "same", 12),
                sample("vllm", 2, "x", 2), sample("sglang", 2, "y", 20),
                sample("vllm", 3, "z", 30, passed=False)]
        results = {row["backend"]: row for row in paired_summary(rows)}
        self.assertEqual((results["vllm"]["valid_n"], results["vllm"]["paired_n"]), (2, 1))
        self.assertEqual(results["vllm"]["tpot_ms_median"], 10)
        self.assertEqual(results["sglang"]["tpot_ms_median"], 12)

    def test_profile_is_loopback_private_and_limits_target_devices(self):
        directory = Path("/tmp/test-qwen-profile")
        normal = profiling_config(directory, "vllm", "tp4-mtp3")
        trace = profiling_config(directory, "vllm", "tp4-mtp3", trace=True)
        self.assertEqual(normal["engine"]["host"], "127.0.0.1")
        self.assertEqual(normal["service"]["gpus"], [0, 1, 2, 3])
        self.assertEqual(normal["service"]["state-dir"], str(directory / "services"))
        self.assertNotEqual(normal["engine"]["port"], trace["engine"]["port"])
        self.assertEqual(normal["engine"]["speculative-config"]["num_speculative_tokens"], 3)
        with self.assertRaises(ValueError):
            profiling_config(directory, "vllm", "tp8")

    def test_sglang_direct_stop_signals_only_owned_api(self):
        service = Mock(cfg={"service": {"backend": "sglang"}}, target="=isolated")
        service.name = "isolated-service"
        service.running.side_effect = [True, False]
        service.last_run.return_value = {"stopped": False}
        with (patch("bench_qwen_engines.subprocess.run", return_value=SimpleNamespace(stdout="12345\n")),
              patch("bench_qwen_engines.process_tree", return_value={12345, 12346}),
              patch("bench_qwen_engines.os.kill") as kill,
              patch("bench_qwen_engines.compute_processes", return_value=[])):
            stop_direct(service)
        kill.assert_called_once_with(12345, signal.SIGTERM)
        service.save_run.assert_called_once_with({"stopped": True})
        service.stop.assert_not_called()

    def test_sglang_custom_profile_uses_an_independent_jit_cache(self):
        directory = Path("/tmp/test-qwen-profile")
        baseline = profiling_config(directory, "sglang", "tp4")["engine-env"]
        candidate = profiling_config(directory, "sglang", "tp4-custom")["engine-env"]
        self.assertNotIn("SGLANG_JIT_CACHE_DIR", baseline)
        self.assertEqual(candidate["SGLANG_JIT_CACHE_DIR"], str(directory / "sglang-custom-jit"))
        self.assertIn("LIBRARY_PATH", candidate)

    def test_length_and_cold_prefix_must_match(self):
        row = {"status": 200, "done": True, "error": None, "input": 8192, "output": 2048,
               "evidence": True, "cached": 0, "finish_reason": "length"}
        self.assertTrue(valid(row, 8192, 2048))
        self.assertFalse(valid(row | {"cached": 16}, 8192, 2048))
        self.assertFalse(valid(row | {"output": 2047}, 8192, 2048))
