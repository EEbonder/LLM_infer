"""Optional host NVTX ranges for the pinned Qwen profiling environments."""

from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import PathFinder
import os
from pathlib import Path
from types import ModuleType
import sys


PREFIX = "qwen.mtp."
_verify = ContextVar("qwen_mtp_verify", default=False)
_draft_extend_manager = ContextVar("qwen_mtp_draft_extend", default=None)


def instrument_environment(
    env: dict[str, str], backend: str, directory: Path, *, mtp: bool
) -> None:
    """Expose the private import hook to a profiling service and its workers."""
    if backend == "vllm" and not mtp:
        return
    if backend not in _WRAPPERS:
        raise ValueError(f"Unknown profiling backend {backend!r}")
    hook_dir = directory / "instrumentation"
    hook_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    (hook_dir / "sitecustomize.py").write_text(
        "from profile_qwen_mtp import install\n"
        f"install({backend!r}, mtp={mtp!r})\n",
        encoding="utf-8",
    )
    source_dir = Path(__file__).resolve().parent
    previous = env.get("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(hook_dir), str(source_dir), previous)))


def _nvtx():
    # A sitecustomize hook must leave engine imports and CUDA initialization alone.
    return sys.modules["torch"].cuda.nvtx


def _mark(name: str, **values: int | str | None) -> None:
    fields = "".join(f"|{key}={value}" for key, value in values.items())
    _nvtx().mark(f"{PREFIX}{name}{fields}")


def _range(function: Callable, name: str, *args, **kwargs):
    nvtx = _nvtx()
    nvtx.range_push(name if name.startswith("qwen.") else f"{PREFIX}{name}")
    try:
        return function(*args, **kwargs)
    finally:
        nvtx.range_pop()


def _label(name: str) -> Callable:
    def decorate(function):
        @wraps(function)
        def marked(*args, **kwargs):
            return _range(function, name, *args, **kwargs)

        return marked

    return decorate


def _vllm_target(function):
    @wraps(function)
    def marked(self, scheduler_output, *args, **kwargs):
        candidates = sum(map(len, scheduler_output.scheduled_spec_decode_tokens.values()))
        if candidates == 0:
            return function(self, scheduler_output, *args, **kwargs)
        state = _verify.set(True)
        try:
            _mark("query", drafts=candidates, raw=scheduler_output.total_num_scheduled_tokens)
            return _range(function, "target_dispatch", self, scheduler_output, *args, **kwargs)
        finally:
            _verify.reset(state)

    return marked


def _vllm_propose(function):
    @wraps(function)
    def marked(self, *args, **kwargs):
        state = _draft_extend_manager.set(self.prefill_cudagraph_manager)
        try:
            return _range(function, "propose", self, *args, **kwargs)
        finally:
            _draft_extend_manager.reset(state)

    return marked


def _vllm_graph(function):
    @wraps(function)
    def marked(self, desc):
        stage = "verify" if _verify.get() else "draft"
        if self is _draft_extend_manager.get():
            stage = "extend"
        elif not _verify.get() and _draft_extend_manager.get() is None:
            return function(self, desc)
        _mark("shape", stage=stage, graph=desc.cg_mode.name, padded=desc.num_tokens,
              width=desc.uniform_token_count, batch=desc.num_reqs)
        return _range(function, stage if stage != "draft" else "draft_graph", self, desc)

    return marked


def _vllm_result(function):
    @wraps(function)
    def marked(self, scheduler_output, model_runner_output):
        scheduled = scheduler_output.scheduled_spec_decode_tokens
        if scheduled and model_runner_output.sampled_token_ids:
            for request_id, tokens in zip(
                model_runner_output.req_ids, model_runner_output.sampled_token_ids
            ):
                drafts = len(scheduled.get(request_id, ()))
                if drafts:
                    sampled = len(tokens)
                    request = self.requests.get(request_id)
                    context = (
                        request.num_prompt_tokens + request.num_output_tokens
                        if request is not None else None
                    )
                    _mark("result", drafts=drafts, sampled=sampled,
                          accepted=max(sampled - self.num_sampled_tokens_per_step, 0),
                          committed_context=context)
        return function(self, scheduler_output, model_runner_output)

    return marked


def _vllm_inputs(function):
    @wraps(function)
    def marked(*args, **kwargs):
        batch = _range(function, "metadata", *args, **kwargs)
        if _verify.get():
            # The engine exports an upper bound on CPU, which can include placeholders.
            upper = batch.seq_lens_cpu_upper_bound
            if upper.device.type == "cpu" and batch.num_reqs == 1:
                _mark("context", upper=int(upper[0]), raw=batch.num_tokens,
                      padded=batch.num_tokens_after_padding)
        return batch

    return marked


def _sglang_round(function):
    @wraps(function)
    def marked(self, batch, *args, **kwargs):
        if batch.forward_mode.is_extend() or batch.forward_mode.is_idle() or batch.is_extend_in_batch:
            return function(self, batch, *args, **kwargs)
        return _range(function, "round", self, batch, *args, **kwargs)

    return marked


def _sglang_decode(function):
    @wraps(function)
    def marked(self, batch, *args, **kwargs):
        if batch.forward_mode.is_decode() and not batch.is_extend_in_batch:
            return _range(function, "qwen.decode.round", self, batch, *args, **kwargs)
        return function(self, batch, *args, **kwargs)

    return marked


def _sglang_target(function):
    @wraps(function)
    def marked(self, *args, **kwargs):
        if not kwargs.get("is_verify", False):
            return function(self, *args, **kwargs)
        batch = kwargs["forward_batch"]
        if not batch.forward_mode.is_idle():
            cpu = batch.seq_lens_cpu
            has_single_host_length = cpu is not None and cpu.device.type == "cpu" and len(cpu) == 1
            context = int(cpu[0]) if has_single_host_length else None
            _mark("query", drafts=batch.spec_info.draft_token_num - 1,
                  raw=batch.input_ids.shape[0], context=context)
        return _range(function, "verify", self, *args, **kwargs)

    return marked


def _sglang_graph(function):
    @wraps(function)
    def marked(self, forward_batch, *args, **kwargs):
        if not forward_batch.forward_mode.is_target_verify():
            return function(self, forward_batch, *args, **kwargs)
        result = _range(function, "verify_graph", self, forward_batch, *args, **kwargs)
        _mark("shape", stage="verify", graph="FULL",
              padded=self.bs * self.captured_req_width,
              width=self.captured_req_width, batch=self.bs)
        return result

    return marked


def _sglang_result(function):
    @wraps(function)
    def marked(self, result, batch):
        tokens = _range(function, "kv", self, result, batch)
        for accepted, emitted in zip(result.num_correct_drafts_per_req_cpu, tokens):
            _mark("result", drafts=result.speculative_num_draft_tokens - 1,
                  sampled=accepted + 1, accepted=accepted, emitted=len(emitted))
        return tokens

    return marked


_VLLM_GPU = "vllm.v1.worker.gpu"
_SGLANG = "sglang.srt"
_WRAPPERS = {
    "vllm": {
        f"{_VLLM_GPU}.model_runner": {
            "GPUModelRunner.execute_model": _vllm_target,
            "GPUModelRunner.prepare_inputs": _vllm_inputs,
        },
        f"{_VLLM_GPU}.cudagraph_utils": {"CudaGraphManager.run_fullgraph": _vllm_graph},
        f"{_VLLM_GPU}.model_states.mamba_hybrid": {
            "MambaHybridModelState.preprocess_state": _label("gdn_prepare"),
            "MambaHybridModelState.postprocess_state": _label("gdn_state"),
        },
        f"{_VLLM_GPU}.spec_decode.target_dependent_ar.speculator": {
            "TargetDependentARSpeculator.propose": _vllm_propose,
            "TargetDependentARSpeculator._prefill": _label("extend"),
        },
        f"{_VLLM_GPU}.spec_decode.autoregressive.speculator": {
            "AutoRegressiveSpeculator._run_multi_step_decode": _label("draft"),
        },
        f"{_VLLM_GPU}.spec_decode.rejection_sampler": {
            "RejectionSampler.__call__": _label("accept"),
        },
        "vllm.v1.core.sched.scheduler": {"Scheduler.update_from_output": _vllm_result},
        "vllm.v1.core.kv_cache_manager": {
            "KVCacheManager.allocate_slots": _label("kv"),
            "KVCacheManager.cache_blocks": _label("kv"),
        },
    },
    "sglang": {
        f"{_SGLANG}.speculative.eagle_worker_v2": {
            "EAGLEWorkerV2.forward_batch_generation": _sglang_round,
            "EagleDraftWorker.draft": _label("draft"),
            "EagleDraftWorker._draft_extend_for_decode": _label("extend"),
        },
        f"{_SGLANG}.speculative.eagle_utils": {
            "eagle_prepare_for_verify": _label("metadata"),
            "eagle_sample": _label("accept"),
        },
        f"{_SGLANG}.speculative.spec_utils": {
            "commit_mamba_states_after_verify": _label("gdn_state"),
        },
        f"{_SGLANG}.model_executor.runner.decode_cuda_graph_runner": {
            "DecodeCudaGraphRunner.execute": _sglang_graph,
        },
        f"{_SGLANG}.managers.tp_worker": {
            "TpModelWorker.forward_batch_generation": _sglang_target,
        },
        f"{_SGLANG}.managers.scheduler_components.batch_result_processor": {
            "SchedulerBatchResultProcessor._resolve_spec_v2_tokens": _sglang_result,
        },
    },
}


class _MarkerLoader(Loader):
    def __init__(self, loader: Loader, targets: dict[str, Callable]):
        self.loader = loader
        self.targets = targets

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        _patch_module(module, self.targets)

    def __getattr__(self, name):
        return getattr(self.loader, name)


def _patch_module(module: ModuleType, targets: dict[str, Callable]) -> None:
    for path, decorate in targets.items():
        owner = module
        for name in path.split(".")[:-1]:
            owner = getattr(owner, name)
        name = path.rsplit(".", 1)[-1]
        setattr(owner, name, decorate(getattr(owner, name)))


class _MarkerFinder(MetaPathFinder):
    def __init__(self, engine: str, mtp: bool):
        self.engine = engine
        self.targets = dict(_WRAPPERS[engine]) if mtp else {}
        if engine == "sglang":
            self.targets[f"{_SGLANG}.managers.scheduler"] = {
                "Scheduler.run_batch": _sglang_decode,
            }

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.targets:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = _MarkerLoader(spec.loader, self.targets[fullname])
        return spec


def install(engine: str, *, mtp: bool = True) -> None:
    """Mark launch sites in this process and its opt-in engine subprocesses."""
    if any(isinstance(finder, _MarkerFinder) and finder.engine == engine for finder in sys.meta_path):
        return
    finder = _MarkerFinder(engine, mtp)
    for name, targets in finder.targets.items():
        if name in sys.modules:
            _patch_module(sys.modules[name], targets)
    sys.meta_path.insert(0, finder)
