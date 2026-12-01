import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import profile_qwen_mtp as markers


class MtpMarkerTests(unittest.TestCase):
    def setUp(self):
        self.nvtx = Mock()
        override = patch.object(markers, "_nvtx", return_value=self.nvtx)
        override.start()
        self.addCleanup(override.stop)

    def test_private_shim_preserves_inherited_pythonpath(self):
        env = {"PYTHONPATH": "/original/pythonpath"}
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            markers.instrument_environment(env, "vllm", directory, mtp=False)
            self.assertEqual(env["PYTHONPATH"], "/original/pythonpath")
            self.assertFalse((directory / "instrumentation").exists())

            markers.instrument_environment(env, "sglang", directory, mtp=False)
            paths = env["PYTHONPATH"].split(os.pathsep)
            self.assertEqual(paths[0], str(directory / "instrumentation"))
            self.assertEqual(paths[-1], "/original/pythonpath")
            self.assertIn("install('sglang', mtp=False)",
                          (Path(paths[0]) / "sitecustomize.py").read_text())

    def test_vllm_dispatch_marks_verify_replay_and_preserves_unmarked_calls(self):
        graph = markers._vllm_graph(lambda self, desc: desc.num_tokens)
        desc = SimpleNamespace(
            cg_mode=SimpleNamespace(name="FULL"),
            num_tokens=4,
            uniform_token_count=4,
            num_reqs=1,
        )
        run = markers._vllm_target(lambda self, scheduler_output: graph(self, desc))
        verified = SimpleNamespace(
            scheduled_spec_decode_tokens={"test": [1, 2, 3]},
            total_num_scheduled_tokens=4,
        )
        self.assertEqual(run(object(), verified), 4)
        self.assertEqual(self.nvtx.range_push.call_args_list[1].args, ("qwen.mtp.verify",))
        self.nvtx.mark.assert_any_call("qwen.mtp.shape|stage=verify|graph=FULL|padded=4|width=4|batch=1")
        self.assertEqual(self.nvtx.range_pop.call_count, 2)

        self.nvtx.reset_mock()
        verified.scheduled_spec_decode_tokens.clear()
        self.assertEqual(run(object(), verified), 4)
        self.nvtx.range_push.assert_not_called()

    def test_sglang_target_only_reads_existing_single_cpu_context(self):
        class HostLengths(list):
            device = SimpleNamespace(type="cpu")

        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            seq_lens_cpu=HostLengths([32768]),
            spec_info=SimpleNamespace(draft_token_num=4),
            input_ids=SimpleNamespace(shape=(4,)),
        )
        target = markers._sglang_target(lambda self, **kwargs: kwargs["forward_batch"])
        self.assertIs(target(None, forward_batch=batch, is_verify=True), batch)
        self.nvtx.mark.assert_called_once_with("qwen.mtp.query|drafts=3|raw=4|context=32768")

        self.nvtx.reset_mock()
        batch.seq_lens_cpu = SimpleNamespace(device=SimpleNamespace(type="cuda"))
        target(None, forward_batch=batch, is_verify=True)
        self.nvtx.mark.assert_called_once_with("qwen.mtp.query|drafts=3|raw=4|context=None")

    def test_decode_marker_excludes_mixed_prefill_and_closes_range_on_exception(self):
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_decode=lambda: True), is_extend_in_batch=True
        )

        @markers._sglang_decode
        def fail(self, batch):
            raise ValueError("worker error")

        with self.assertRaisesRegex(ValueError, "worker error"):
            fail(None, batch)
        self.nvtx.range_push.assert_not_called()

        batch.is_extend_in_batch = False
        with self.assertRaisesRegex(ValueError, "worker error"):
            fail(None, batch)
        self.nvtx.range_push.assert_called_once_with("qwen.decode.round")
        self.nvtx.range_pop.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
