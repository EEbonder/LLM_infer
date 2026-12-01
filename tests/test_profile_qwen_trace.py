import sqlite3
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, call, patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from profile_qwen_trace import trace_ranks, trace_request


class TraceRankTests(unittest.TestCase):
    def test_nvml_process_mapping_does_not_assume_sqlite_device_ordinal(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "capture.sqlite"
            db = sqlite3.connect(path)
            with db:
                db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, globalPid, graphNodeId)")
                db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?)", [
                    (8, 122 << 24, 4), (8, 122 << 24, 0), (13, 125 << 24, 5),
                ])
            db.close()
            ranks = trace_ranks(path, [0, 1], {122: 0, 125: 1})
        self.assertEqual([(r["device_id"], r["gpu_id"], r["rank"]) for r in ranks], [(8, 0, 0), (13, 1, 1)])
        self.assertEqual([(r["kernel_count"], r["graph_node_kernel_count"]) for r in ranks], [(2, 1), (1, 1)])

    def test_vllm_session_is_stopped_after_worker_capture_returns(self):
        args = SimpleNamespace(backend="vllm", output_tokens=512, seed=1947, rounds=30, skip_chunks=24)
        sample = SimpleNamespace(case=None, token_ids=[1], input_sha256="fixture")
        client = MagicMock()

        def generated(*_, on_chunk, **__):
            on_chunk(24)
            return {"output": 512}

        with (patch("profile_qwen_trace.prepare_case", return_value=sample),
              patch("profile_qwen_trace.request", side_effect=generated),
              patch("profile_qwen_trace.nvlink_sample", return_value={}),
              patch("profile_qwen_trace.api_client", return_value=client)):
            trace_request(args, {"service": {"gpus": [0]}}, None, 8192, Path("."))
        self.assertEqual(client.__enter__.return_value.post.call_args_list, [
            call("/start_profile", json={"delay_iterations": 1, "max_iterations": 30}),
            call("/stop_profile"),
        ])


if __name__ == "__main__":
    unittest.main()
