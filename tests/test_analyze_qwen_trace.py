import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_qwen_trace import (
    Span, align_rounds, export, intersection_duration, marker_details,
    sglang_round_results, union, vllm_round_result,
)


class TraceTests(unittest.TestCase):
    def test_wall_and_overlap_retain_only_unions(self):
        a = union([(3, 9), (7, 12), (15, 22)])
        b = union([(2, 5), (8, 16), (22, 25)])
        self.assertEqual(a, [(3, 12), (15, 22)])
        self.assertEqual(intersection_duration(a, b), 7)

    def test_shapes_have_real_stage_but_no_inferred_output(self):
        shape = marker_details([
            {"name": "qwen.mtp.query", "drafts": "3", "raw": "4"},
            {"name": "qwen.mtp.shape", "stage": "verify", "graph": "FULL", "padded": "8", "width": "4",
             "batch": "2"},
            {"name": "qwen.mtp.result", "drafts": "3", "sampled": "4", "accepted": "3"},
        ])
        self.assertEqual((shape["draft_tokens"], shape["query_tokens"], shape["verify_padded"]), (3, 4, 8))
        self.assertNotIn("accepted_tokens", shape)


    def test_rank_alignment_uses_context_after_clipped_edge(self):
        def row(index, length, start):
            return dict(round=index, context_tokens=length, gpu_begin_ns=start, gpu_end_ns=start+10)
        matched = list(align_rounds({0: [row(1, 200, 0), row(2, 204, 10)],
                                     1: [row(1, 204, 11)]}, {"tp": 2}))
        self.assertEqual(len(matched), 1)
        self.assertEqual(matched[0]["rank_round_indices"], "2,1")
        self.assertEqual(matched[0]["alignment_validation"], "Q/K and GPU spans agree")

    def test_rank_alignment_can_use_gpu_overlap_when_context_is_missing(self):
        def row(index, start):
            return dict(round=index, gpu_begin_ns=start, gpu_end_ns=start+10)
        result = list(align_rounds({0: [row(1, 1), row(2, 21), row(3, 45)],
                                    1: [row(1, 22), row(2, 46)]}, {"tp": 2}))
        self.assertEqual([r["rank_round_indices"] for r in result], ["2,1", "3,2"])
        self.assertEqual(result[0]["alignment_validation"], "GPU spans overlap")

    def test_vllm_result_requires_unique_mark_and_confirmed_commit_for_emitted_count(self):
        results = [
            {"time_ns": 30, "accepted": "2", "sampled": "3", "committed_context": "200"},
            {"time_ns": 70, "accepted": "1", "sampled": "2", "committed_context": "203"},
        ]
        phases = {"Accept": [Span(20, 24, "accept", 1)]}
        self.assertEqual(vllm_round_result(results, phases, 40)["emitted_tokens"], 3)
        self.assertEqual(vllm_round_result(results, phases, 80), {})
        self.assertNotIn("emitted_tokens", vllm_round_result(results[1:], phases, 80))

    def test_sglang_delayed_result_is_joined_to_previous_query(self):
        first, second = Span(10, 20, "qwen.mtp.round", 1), Span(30, 40, "qwen.mtp.round", 1)
        marks = [
            {"name": "qwen.mtp.query", "tid": 1, "time_ns": 11, "context": "200"},
            {"name": "qwen.mtp.result", "tid": 1, "time_ns": 25, "emitted": "1"},
            {"name": "qwen.mtp.query", "tid": 1, "time_ns": 31, "context": "204"},
            {"name": "qwen.mtp.result", "tid": 1, "time_ns": 45, "emitted": "4",
             "sampled": "4", "accepted": "3"},
        ]
        mapped = sglang_round_results([first, second], marks)
        self.assertEqual((mapped[first]["emitted_tokens"], mapped[first]["result_marker_ns"]), (4, 45))
        self.assertNotIn(second, mapped)

    def test_correlation_is_process_local_and_excludes_edges(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            capture = directory / "capture.json"
            capture.write_text(json.dumps(dict(run_id="fixture", engine="vllm", profile="tp2-mtp3",
                tp=2, gpus=[0, 1], input_tokens=8192, mtp_depth=3, sample_rounds=1,
                ranks=[{"rank": 0, "pid": 101, "device_id": 0}, {"rank": 1, "pid": 102, "device_id": 1}])))
            with sqlite3.connect(directory / "capture.sqlite") as conn:
                conn.executescript("""
                    CREATE TABLE StringIds (id INT, value TEXT);
                    INSERT INTO StringIds VALUES (1, 'cudaGraphLaunch_v10000'), (2, 'Marlin<T>()'),
                        (3, 'Marlin'), (4, 'custom_all_reduce<T>()'), (5, 'custom_all_reduce');
                    CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INT, end INT, globalTid INT,
                        correlationId INT, nameId INT);
                    CREATE TABLE NVTX_EVENTS (start INT, end INT, globalTid INT, text TEXT);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, correlationId INT,
                        globalPid INT, deviceId INT, streamId INT, demangledName INT, shortName INT, graphNodeId INT);
                """)
                for device, pid in enumerate((101, 102)):
                    process = pid << 24
                    tid = process | 37
                    for count in range(3):
                        t = 100 * count + 2 * device
                        conn.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)",
                                     (t, t+79, tid, "qwen.mtp.round"))
                        conn.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)",
                                     (t+1, t+75, tid, "qwen.mtp.verify_graph" if device == 0 else "qwen.mtp.draft"))
                        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,?)",
                                     (t+10, t+15, tid, count+1, 1))
                        for begin, end, demangled, short, node in [(20, 50, 2, 3, 42), (42, 60, 4, 5, 43)]:
                            conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?)",
                                         (t+begin, t+end, count+1, process, device, 1, demangled, short, node))
            extracted = export([capture], directory / "derived", None)
            self.assertEqual(len(extracted["mtp-kernels"]), 4)
            self.assertEqual({row["execution_phase"] for row in extracted["mtp-kernels"]
                              if row["rank"] == 0}, {"Verify"})
            self.assertEqual({row["execution_phase"] for row in extracted["mtp-kernels"]
                              if row["rank"] == 1}, {"Draft"})
            for rank in extracted["trace-ranks"]:
                self.assertEqual(rank["sample_rounds"], 1)
                self.assertEqual(rank["discarded_gpu_events"], 4)
                self.assertEqual(rank["gpu_kernel_sum_ms"], .000048)
                self.assertEqual(rank["gpu_wall_ms"], .000040)
                self.assertEqual(rank["communication_compute_overlap_ms"], .000008)
            summary = extracted["trace-summary"][0]
            self.assertEqual(summary["window_wall_ms"], .000042)
            self.assertEqual(summary["rank_first_round_start_skew_ms"], .000002)
            self.assertEqual(summary["observed_ranks"], 2)


if __name__ == "__main__":
    unittest.main()
