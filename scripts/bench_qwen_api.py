"""测量本地 API 的长上下文、流式输出和并发。每条请求默认预留 256 个输出 tokens。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import blake2s
import json
from pathlib import Path
import random
import re
import sys
from statistics import median
from threading import Barrier, Event, Thread
from time import perf_counter
import uuid

import httpx

from qwen_service import CONFIG, ROOT, Service, api_client, gpu_info, load_config, model_name


GAUGES = (
    "vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
    "sglang:num_running_reqs", "sglang:num_queue_reqs", "sglang:full_token_usage",
    "sglang:token_usage", "sglang:mamba_usage", "sglang:spec_accept_length", "sglang:spec_accept_rate",
    "sglang:max_total_num_tokens", "sglang:startup_time_seconds", "sglang:startup_cuda_graph_time_seconds",
)
COUNTERS = (
    "vllm:num_preemptions_total", "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total", "vllm:admission_rejections_total",
    "vllm:prompt_tokens_total", "vllm:generation_tokens_total",
    "vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
    "sglang:prompt_tokens_total", "sglang:generation_tokens_total", "sglang:cached_tokens_total",
    "sglang:num_retracted_requests_total", "sglang:num_aborted_requests_total",
    "sglang:cuda_graph_passes_total", "sglang:spec_verify_calls_total",
)
HISTOGRAMS = (
    "vllm:time_to_first_token_seconds", "vllm:request_time_per_output_token_seconds",
    "vllm:inter_token_latency_seconds", "vllm:e2e_request_latency_seconds",
    "vllm:request_queue_time_seconds", "vllm:request_prefill_time_seconds",
    "vllm:request_decode_time_seconds", "vllm:request_prefill_kv_computed_tokens",
    "sglang:time_to_first_token_seconds", "sglang:inter_token_latency_seconds",
    "sglang:e2e_request_latency_seconds", "sglang:queue_time_seconds",
)

ENGINE_GAUGES = {
    "num_requests_running": ("vllm:num_requests_running", "sglang:num_running_reqs"),
    "num_requests_waiting": ("vllm:num_requests_waiting", "sglang:num_queue_reqs"),
    "kv_cache_usage_perc": ("vllm:kv_cache_usage_perc", "sglang:full_token_usage"),
}


def common_gauges(metrics: dict[str, float]) -> dict[str, float]:
    # 引擎内部指标保留原名，只对通用峰值字段做映射。
    return {name: metrics[source] for name, sources in ENGINE_GAUGES.items()
            for source in sources if source in metrics}


def read_metrics(client, include_histograms=True):
    response = client.get("/metrics")
    response.raise_for_status()
    return parse_metrics(response.text, include_histograms)


def parse_metrics(text, include_histograms=True):
    values = {}
    buckets = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        series, value = line.rsplit(None, 1)
        name = series.split("{", 1)[0]
        base, _, suffix = name.rpartition("_")
        if name in GAUGES or (include_histograms and
                              (name in COUNTERS or (base in HISTOGRAMS and suffix in ("sum", "count")))):
            values[name] = values.get(name, 0.0) + float(value)
        if include_histograms and base in HISTOGRAMS and suffix == "bucket":
            bound = float(re.search(r'(?:\{|,)le="([^"]+)"', series)[1])
            counts = buckets.setdefault(base, {})
            counts[bound] = counts.get(bound, 0.0) + float(value)
    return values, buckets


def quantile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower), 4)


def bucket_quantile(buckets, observations, q):
    previous_bound = previous_count = 0
    for bound, count in sorted(buckets.items()):
        if count >= observations * q and count > previous_count:
            if bound == float("inf"):
                return None
            part = (observations * q - previous_count) / (count - previous_count)
            return round(previous_bound + part * (bound - previous_bound), 6)
        previous_bound, previous_count = bound, count
    return None


def summarize_engine(delta, before, after):
    result = {}
    for metric in HISTOGRAMS:
        count = int(delta.get(metric + "_count", 0))
        if count <= 0:
            continue
        buckets = {bound: total - before.get(metric, {}).get(bound, 0)
                   for bound, total in after.get(metric, {}).items()}
        result[metric] = {
            "count": count,
            "mean": round(delta[metric + "_sum"] / count, 6),
            "p50_bucket_estimate": bucket_quantile(buckets, count, 0.50),
            "p95_bucket_estimate": bucket_quantile(buckets, count, 0.95),
        }
    return result


def speculative_metrics(delta):
    steps, drafted, accepted = (
        int(delta.get(f"vllm:spec_decode_num_{metric}_total", 0))
        for metric in ("drafts", "draft_tokens", "accepted_tokens")
    )
    if steps == 0:
        return None
    return {
        "drafts": steps, "draft_tokens": drafted, "accepted_tokens": accepted,
        "acceptance_rate": round(accepted / drafted, 6) if drafted else None,
        "mean_acceptance_length": round(1 + accepted / steps, 6),
    }


def load_tokenizer(cfg: dict):
    model_path = ROOT / cfg["service"]["model"]
    mode = cfg["engine"].get("tokenizer-mode", "auto")
    if mode == "auto":
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    from vllm.tokenizers import get_tokenizer

    return get_tokenizer(str(model_path), tokenizer_mode=mode, local_files_only=True)


def token_length(tokenizer, messages, tools=None, effort=None):
    options = {"enable_thinking": effort is not None}
    if effort:
        options["reasoning_effort"] = effort
    if tools:
        options["tools"] = tools
    rendered = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, **options
    )
    return len(tokenizer.encode(rendered, add_special_tokens=False, verbose=False))


def make_case(tokenizer, target, seed, corpus, output_tokens=256, task=None, *, tools=None, effort=None,
              reserve=500, linked_ledger=False):
    rng = random.Random(seed)
    values = [str(rng.randrange(100000, 999999)) for _ in range(3)]
    # 三段不同的代码填充避免将同一段内容反复复制。标记位于开头、中间和结尾。
    size = (target - reserve) // 4 * 2
    offset = seed % 631
    blocks = []
    for chunk in range(2):
        index = offset + chunk * (size + 20)
        blocks.append(tokenizer.decode(corpus[index:index + size], clean_up_tokenization_spaces=False))
    question = (
        "Read the archive below. The NOTES and other symbols are unrelated. "
        "Find ROUTE_CODE in the beginning, TEST_CODE in the middle, RELEASE_CODE at the end. "
        "Start the answer with a JSON object with keys route, test, release in that order. "
        "Copy the numeric values exactly. "
    )
    expected = dict(zip(("route", "test", "release"), values))
    opening, middle, closing = (
        f"Primary registry ROUTE_CODE = {values[0]}.",
        f"Validated tests TEST_CODE = {values[1]}.",
        f"Release record RELEASE_CODE = {values[2]}.",
    )
    if linked_ledger:
        original, moved, written_off = rng.sample(range(20, 100), 3)
        opening += f" The selected calibration asset starts with {original} units."
        middle += f" Route {values[0]} added {moved} units against this test record."
        closing += (
            f" Test {values[1]} authorizes a write-off of {written_off} units in this release. "
            "A separate maintenance release wrote off 17 units on another asset."
        )
        question += (
            "Add an integer remaining to the JSON. Reconcile the selected asset by applying only "
            "the route's addition and the release write-off for its test record. "
        )
        expected["remaining"] = str(original + moved - written_off)
    if task:
        question += f"After the JSON, {task}\n"
    elif linked_ledger and output_tokens > 256:
        question += (
            "After the JSON, write a reconciliation handover for the asset. Explain the evidence "
            "chain and excluded adjustment, then give a complete Python unittest module for "
            "reconcile(initial_units, changes, route, test). Each change has a signed quantity, route "
            "and test ID. Include the selected asset's exact values as a regression and cases for "
            "mismatched IDs, duplicate entries, zero balance, invalid quantities and rollback. "
            "Give the assumptions, expected results and how to verify the ledger after corrections.\n"
        )
    elif output_tokens > 256:
        question += (
            "After the JSON, write a Python pytest module for a parse_endpoint(text) function "
            "that returns scheme, host and optional port, raises ValueError on invalid input "
            "and accepts bracketed IPv6 addresses. Provide at least 20 distinct cases for valid "
            "URLs, default ports, explicit ports, IPv6, Unicode and malformed inputs. "
            "Alongside each group, briefly explain the regression it covers. "
            "This test suite is independent of the archive codes.\n"
        )
    else:
        question += "Output just the JSON.\n"
    prefix = question + f"\n{opening}\n" + blocks[0]
    prefix += f"\n{middle}\n" + blocks[1]
    tail = f"\n{closing}\nStart with the JSON containing the three codes."
    if linked_ledger:
        tail += " Include the reconciled remaining amount in that same JSON."
    if task:
        tail += " Then complete the task described at the start."
    elif linked_ledger and output_tokens > 256:
        tail += " Then write the requested reconciliation handover and unit tests."
    elif output_tokens > 256:
        tail += " Then write the requested pytest module."
    messages = [{"role": "user", "content": prefix + tail}]
    gap = target - token_length(tokenizer, messages, tools, effort)
    if gap < 0:
        raise ValueError(f"生成的验证题比目标超出 {-gap} tokens")
    for _ in range(4):
        messages[0]["content"] = prefix + "\n" + " unit" * gap + tail
        diff = target - token_length(tokenizer, messages, tools, effort)
        if diff == 0:
            break
        gap += diff
    actual = token_length(tokenizer, messages, tools, effort)
    if actual != target:
        raise ValueError(f"验证题长度期望 {target}，实际 {actual}")
    return messages, expected, uuid.uuid4().hex


def compare_evidence(answer, expected):
    match = re.search(r"\{[^{}]*\}", answer, flags=re.DOTALL)
    if not match:
        return False
    try:
        result = json.loads(match[0])
    except ValueError:
        return False
    return all(str(result.get(k)) == value for k, value in expected.items())


class ChatStream:
    """解析同一份 SSE 数据用于同步和异步基准。生成内容只留在内存。"""

    def __init__(self):
        self.parts: list[str] = []
        self.gaps: list[float] = []
        self.calls: dict[int, dict] = {}
        self.first = self.last = None
        self.usage = {}
        self.metrics = {}
        self.spec_tokens = {}
        self.finish_reason = self.error = None
        self.done = False

    @property
    def answer(self):
        return "".join(self.parts)

    def feed(self, line: str, when: float | None = None):
        if line == "data: [DONE]":
            self.done = True
        elif line.startswith("data: "):
            event = json.loads(line[6:])
            self.usage = event.get("usage") or self.usage
            self.metrics = event.get("metrics") or self.metrics
            spec = (event.get("sglext") or {}).get("spec_tokens_details")
            if isinstance(spec, dict):
                self.spec_tokens = spec
            if error := event.get("error"):
                self.error = error.get("code") or error.get("type") or "stream_error"
            for choice in event.get("choices", []):
                self.finish_reason = choice.get("finish_reason") or self.finish_reason
                delta = choice.get("delta") or {}
                content = choice.get("text") or delta.get("content")
                if content:
                    self.parts.append(content)
                calls = delta.get("tool_calls") or []
                for part in calls:
                    call = self.calls.setdefault(part["index"], {
                        "type": "function", "function": {"name": "", "arguments": ""},
                    })
                    if part.get("id"):
                        call["id"] = part["id"]
                    for field, value in (part.get("function") or {}).items():
                        if field in call["function"] and value:
                            call["function"][field] += value
                if content or delta.get("reasoning") or delta.get("reasoning_content") or calls:
                    now = when if when is not None else perf_counter()
                    if self.last is not None:
                        self.gaps.append((now - self.last) * 1000)
                    else:
                        self.first = now
                    self.last = now

    def stats(self, start: float):
        elapsed = perf_counter() - start
        generated = self.usage.get("completion_tokens") or 0
        reasoning = (self.usage.get("completion_tokens_details") or {}).get(
            "reasoning_tokens", self.usage.get("reasoning_tokens")
        )
        decode = self.last - self.first if self.first is not None else 0
        return {
            "input": self.usage.get("prompt_tokens"), "output": generated,
            "total_tokens": self.usage.get("total_tokens"),
            "cached": (self.usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "reasoning_tokens": reasoning,
            "answer_tokens": generated - reasoning if reasoning is not None and not self.calls else None,
            "usage_reported": bool(self.usage),
            "ttft_s": round(self.first - start, 4) if self.first is not None else None,
            "tpot_ms": round(decode * 1000 / (generated - 1), 3) if generated > 1 and decode else None,
            "decode_tokens_s": round((generated - 1) / decode, 3) if generated > 1 and decode else None,
            "e2e_tokens_s": round(generated / elapsed, 3),
            "sse_chunks": len(self.gaps) + (self.first is not None),
            "sse_gap_samples": len(self.gaps),
            "sse_gap_p50_ms": quantile(self.gaps, 0.50),
            "sse_gap_p95_ms": quantile(self.gaps, 0.95),
            "sse_gap_p99_ms": quantile(self.gaps, 0.99),
            "sse_gap_max_ms": round(max(self.gaps), 4) if self.gaps else None,
            "elapsed_s": round(elapsed, 4),
            "done": self.done, "finish_reason": self.finish_reason, "error": self.error,
            **({"server_metrics": self.metrics} if self.metrics else {}),
            **({"sglang_speculative": self.spec_tokens} if self.spec_tokens else {}),
        }


def request(cfg, case, *, wait=None, fill_output=False, output_tokens=256, epoch=None,
            first_token=None, wait_for=(), effort=None, quality_check=None, prompt_token_ids=None,
            sampling_seed=None, on_chunk=None):
    messages, expected, salt = case
    if wait:
        wait.wait()
    if not all(event.wait(timeout=180) for event in wait_for):
        return {"status": None, "output": 0, "evidence": False, "error": "短请求未开始输出"}
    start = perf_counter()
    flow = ChatStream()
    status = None
    error = None
    try:
        with api_client(cfg) as client:
            body = {
                "model": model_name(cfg), "cache_salt": salt,
                "stream": True, "stream_options": {"include_usage": True},
                "max_tokens": output_tokens, "temperature": 0,
            }
            endpoint = "/v1/chat/completions"
            if prompt_token_ids is None:
                body.update(messages=messages, chat_template_kwargs={"enable_thinking": effort is not None})
                if effort:
                    body["chat_template_kwargs"]["reasoning_effort"] = effort
            else:
                endpoint = "/v1/completions"
                body["prompt"] = prompt_token_ids
            if sampling_seed is not None:
                body["seed"] = sampling_seed
            if fill_output:
                body.update(min_tokens=output_tokens, ignore_eos=True)
            if cfg["engine"].get("speculative-config") and cfg["service"].get("backend") == "sglang":
                body["return_spec_tokens_details"] = True
            with client.stream("POST", endpoint, json=body) as stream:
                status = stream.status_code
                if status != 200:
                    error = f"http_{status}"
                else:
                    for line in stream.iter_lines():
                        previous = flow.last
                        flow.feed(line)
                        if first_token is not None and flow.first is not None:
                            first_token.set()
                        if on_chunk is not None and flow.last != previous:
                            on_chunk(len(flow.gaps) + 1)
    except (httpx.HTTPError, ValueError) as exc:
        error = type(exc).__name__
    evidence = compare_evidence(flow.answer, expected)
    stats = flow.stats(start)
    return {
        **stats, "status": status,
        "start_offset_s": round(start - epoch, 4) if epoch is not None else None,
        "evidence": evidence, "error": error or flow.error,
        **({"quality": quality_check(flow.answer, evidence)} if quality_check else {}),
    }


def run_group(cfg, cases, fill_output=False, budgets=None, long_after_short=False, *, effort=None,
              quality_check=None, prompt_token_ids=None, sampling_seed=None):
    done = Event()
    peak_memory = {}
    peak_metrics = {}
    util_samples = {}
    budgets = budgets or [256] * len(cases)
    ready = [Event() for _ in cases]
    with api_client(cfg, timeout=3) as metrics_client:
        before, before_buckets = read_metrics(metrics_client)

        def sample():
            while not done.is_set():
                try:
                    values, _ = read_metrics(metrics_client, include_histograms=False)
                    for name, value in values.items():
                        peak_metrics[name] = max(peak_metrics.get(name, 0), value)
                    data = gpu_info()
                    for index in cfg["service"]["gpus"]:
                        peak_memory[index] = max(peak_memory.get(index, 0), int(data[index][1]))
                        util_samples.setdefault(index, []).append(int(data[index][3]))
                except (httpx.HTTPError, OSError, ValueError):
                    pass
                done.wait(0.5)

        sampler = Thread(target=sample, daemon=True)
        sampler.start()
        start = perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=len(cases)) as pool:
                barrier = Barrier(len(cases))
                futures = [
                    pool.submit(
                        request, cfg, case, wait=barrier, fill_output=fill_output,
                        output_tokens=budgets[i], epoch=start, first_token=ready[i],
                        wait_for=ready[1:] if long_after_short and i == 0 else (), effort=effort,
                        quality_check=quality_check,
                        prompt_token_ids=prompt_token_ids[i] if prompt_token_ids is not None else None,
                        sampling_seed=sampling_seed,
                    )
                    for i, case in enumerate(cases)
                ]
                results = [future.result() for future in futures]
                elapsed = perf_counter() - start
        finally:
            done.set()
            sampler.join()
        after, after_buckets = read_metrics(metrics_client)
    delta = {name: after[name] - before.get(name, 0)
             for name in after if name.endswith(("_total", "_sum", "_count"))}
    peaks = common_gauges(peak_metrics)
    return {
        "requests": results, "gpu_peak_MiB": peak_memory,
        "gpu_util_sample_median_pct": {index: median(values) for index, values in util_samples.items()},
        "gpu_util_sample_peak_pct": {index: max(values) for index, values in util_samples.items()},
        "peak_running": peaks.get("num_requests_running"),
        "peak_waiting": peaks.get("num_requests_waiting"),
        "peak_kv_fraction": peaks.get("kv_cache_usage_perc"),
        "native_peaks": peak_metrics,
        "elapsed_s": round(elapsed, 4),
        "group_output_tokens_s": round(sum(row["output"] for row in results) / elapsed, 3),
        "metrics_delta": delta,
        "engine_histograms": summarize_engine(delta, before_buckets, after_buckets),
        "speculative": speculative_metrics(delta),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG, type=Path)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--group", action="append", help="每组并发输入长度，例如 131072,32768,65536")
    parser.add_argument("--seed", type=int, default=1947)
    parser.add_argument("--warm", action="store_true", help="追加一次相同前缀的请求")
    parser.add_argument("--full-output", action="store_true", help="生成满预留的输出 tokens")
    parser.add_argument("--output-tokens", type=int,
                        help="输出上限。接近窗口上限时自动减至剩余预算，至少预留 256")
    parser.add_argument("--task", help="自然交付任务，使用 configs/bench-long.yaml 中的任务名")
    parser.add_argument("--repeats", type=int, default=1, help="每组重复次数，每轮冷测使用独立前缀盐")
    parser.add_argument("--linked-ledger", action="store_true", help="检验跨前、中、尾记录的台账核算")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"),
                        help="用指定思考强度测试长输出")
    parser.add_argument("--long-after-short", action="store_true",
                        help="组内首条长请求在其余请求开始输出后发出")
    parser.add_argument("--label", help="写入 JSONL 的测试配置名称")
    parser.add_argument("--output", type=Path, help="带实测指标的 JSONL 文件")
    args = parser.parse_args()
    cfg = Service(load_config(args.config, args.overlay)).active_config()
    prefill_batch = cfg["engine"]["max-num-batched-tokens"]
    sglang = cfg.get("sglang")
    tokenizer = load_tokenizer(cfg)
    task = None
    if args.task:
        import yaml
        from bench_qwen_workload import archive, prepare_delivery, validate_budget, validate_delivery

        tasks = yaml.safe_load((ROOT / "configs/bench-long.yaml").read_text())["tasks"]
        if args.task not in tasks:
            parser.error(f"未知交付任务 {args.task}")
        if args.full_output or args.linked_ledger or args.long_after_short:
            parser.error("交付任务使用自然输出和单请求")
        task = tasks[args.task]
    default_groups = [str(task["input"])] if task else ["32768", "65536", "131072", "196608", "245760", "261888"]
    groups = [list(map(int, group.split(","))) for group in args.group or default_groups]
    default_output = task["budget"] if task else 256
    output_tokens = args.output_tokens if args.output_tokens is not None else default_output
    if args.repeats < 1 or output_tokens < 256:
        parser.error("重复次数须为正数，输出预算至少 256 tokens")
    max_len = cfg["engine"]["max-model-len"]
    for group in groups:
        if min(group) < 1024 or max(group) + 256 > max_len:
            parser.error("每条输入至少 1024 tokens，并须给输出留 256 tokens")
        if args.long_after_short and (len(group) < 2 or group[0] <= max(group[1:])):
            parser.error("--long-after-short 需要首条为最长输入，且至少一条短请求")
        if task:
            if len(group) != 1:
                parser.error("交付任务每组使用一个输入长度")
            try:
                validate_budget(group[0], output_tokens, max_len,
                                cfg["engine"]["override-generation-config"]["max_new_tokens"])
            except ValueError as exc:
                parser.error(str(exc))
    largest = max(map(max, groups))
    if task:
        corpus = archive(tokenizer, largest)
    else:
        text = "".join(f"\ndef unit_{i}(source):\n    return source.get('case_{i*7919:08x}', '{i:06d}')\n"
                       for i in range((largest + 14000) // 12))
        corpus = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    all_ok = True
    for group in groups:
        budgets = [min(output_tokens, max_len - length) for length in group]
        # 自然任务在不同窗口下沿用同一组判定样本。合成容量组按输入长度取种子。
        group_id = 0 if task else int.from_bytes(blake2s(str(group).encode(), digest_size=4).digest(), "big")
        for repetition in range(1, args.repeats + 1):
            seed = args.seed + group_id + repetition - 1
            quality_check = None
            if task:
                case, expected_decisions = prepare_delivery(
                    tokenizer, corpus, task | {"input": group[0], "budget": budgets[0]}, seed, args.reasoning_effort,
                )
                cases = [case]

                def quality_check(answer, evidence):
                    return validate_delivery(answer, task, evidence, expected_decisions)
            else:
                cases = [make_case(tokenizer, length, seed + i, corpus, budget,
                                   effort=args.reasoning_effort, linked_ledger=args.linked_ledger,
                                   reserve=800 if args.linked_ledger else 500)
                         for i, (length, budget) in enumerate(zip(group, budgets))]
            for cache in (("cold", "warm") if args.warm else ("cold",)):
                started = datetime.now().astimezone().isoformat(timespec="milliseconds")
                result = run_group(cfg, cases, args.full_output, budgets, args.long_after_short,
                                   effort=args.reasoning_effort, quality_check=quality_check)
                passed = all(
                    r["status"] == 200 and r["done"] and not r["error"] and r["evidence"]
                    and r["input"] == target and (cache != "cold" or r["cached"] == 0)
                    and (not args.full_output or r["output"] == budget)
                    and (not task or (r["finish_reason"] == "stop" and r["quality"]["complete"]))
                    for r, target, budget in zip(result["requests"], group, budgets)
                )
                result.update({
                    "label": args.label, "cache": cache, "targets": group, "seed": seed,
                    "model": model_name(cfg), "max_model_len": max_len, "task": args.task,
                    "kind": "capacity" if args.full_output else "workload" if task else "api",
                    "linked_ledger": args.linked_ledger, "reasoning_effort": args.reasoning_effort,
                    "started_at": started,
                    "repetition": repetition, "pass": passed, "output_budgets": budgets,
                    "start_policy": "short_first" if args.long_after_short else "barrier",
                    "tp": cfg["engine"]["tensor-parallel-size"],
                    "gpus": cfg["service"]["gpus"],
                    "max_num_seqs": cfg["engine"]["max-num-seqs"],
                    "enforce_eager": cfg["engine"].get("enforce-eager", False),
                    "graph_mode": cfg["engine"].get("compilation-config", {}).get("cudagraph_mode"),
                    "speculative_config": cfg["engine"].get("speculative-config"),
                    "prefill_batch": prefill_batch,
                    "long_prefill_limit": None if sglang else cfg["engine"].get("long-prefill-token-threshold", 0),
                    **({"prefill_chunk": sglang.get("chunk", prefill_batch)} if sglang else {}),
                })
                line = json.dumps(result, ensure_ascii=False)
                print(line, flush=True)
                if args.output:
                    with args.output.open("a") as out:
                        print(line, file=out)
                all_ok &= passed
    return 0 if all_ok else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["multi"]:
        from bench_qwen_multi import main as multi_main

        sys.exit(multi_main(sys.argv[2:]))
    sys.exit(main())
