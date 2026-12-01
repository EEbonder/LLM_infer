"""从统一网关压测多用户。API 密钥从私有文件读取。"""

import argparse
import asyncio
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

import httpx
from transformers import AutoTokenizer

from bench_qwen_api import ChatStream, common_gauges, compare_evidence, make_case, parse_metrics, quantile
from qwen_cluster import CONFIG, Cluster
from qwen_service import ROOT, gpu_info


MODEL = "qwen3.8-27b-fp8"
SCENARIOS = ("single", "ordinary4", "ordinary6", "agent6", "burst10", "burst15", "long-mix", "rounds")
METRICS = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc", "num_preemptions_total",
           "prefix_cache_hits_total", "prefix_cache_queries_total", "generation_tokens_total")


@dataclass
class Job:
    user: int
    label: str
    target: int
    offset: float
    messages: list
    tokens: int
    evidence: dict


def make_workloads(tokenizer, corpus, names):
    def job(user, label, length, offset, seed, tokens=128):
        tasks = (
            "summarize the archive's functions and how they filter records.",
            "write a short Python script to validate the record schema before analysis.",
            "identify a failure mode and propose three regression tests.",
            "derive type annotations for the archive functions and explain their inputs.",
            "outline a safe way to consolidate repeated archive functions.",
            "describe how you would debug incorrect aggregate values in the archive.",
        )
        task = tasks[user % len(tasks)] if "round" not in label and length != 261888 else None
        messages, values, _ = make_case(tokenizer, length, seed, corpus,
                                        output_tokens=256 if length == 261888 else 512, task=task)
        return Job(user, label, length, offset, messages, tokens, values)

    sizes = [4096, 8192, 16384, 8192, 16384, 32768]
    batches = {}
    for name in names:
        if name == "single":
            batches[name] = [job(0, "u0-single", 8192, 0, 1300, 256)]
        elif name in ("ordinary4", "ordinary6"):
            count = int(name[-1])
            batches[name] = [job(i, f"u{i}-work", sizes[i], 0.7 * i, 1400 + count * 10 + i)
                             for i in range(count)]
        elif name == "agent6":
            batches[name] = [
                job(i, f"u{i}-parent", sizes[i], 0.55 * i, 1600 + i)
                for i in range(6)
            ] + [
                job(i, f"u{i}-child{j}", 4096 * (j + 1), 0.55 * i + 0.8 + j * 0.13,
                    1700 + i * 10 + j, tokens=96)
                for i in (0, 2, 4) for j in range(2)
            ]
        elif name in ("burst10", "burst15"):
            count = int(name[5:])
            batches[name] = [
                job(i, f"u{i}-burst{j}", 4096 * (1 + (i + j) % 3), j * 0.07,
                    1800 + (count - 10) * 40 + 10 * i + j, tokens=96)
                for i in range(count) for j in range(2)
            ]
        elif name == "long-mix":
            batches[name] = [job(0, "u0-256k", 261888, 0, 2300, 256),
                             job(1, "u1-128k", 131072, 0.9, 2301)] + [
                job(i, f"u{i}-short", sizes[i - 2], 2.5 + (i - 2) * 0.35, 2301 + i)
                for i in range(2, 6)
            ]
        else:
            batches[name] = [job(0, "u0-round1", 8192, 0, 2400, tokens=128),
                             job(1, "u1-round1", 8192, 0, 2400, tokens=128)]
    return batches


async def generate(client, keys, job, *, options=None, cancelled=None):
    await asyncio.sleep(job.offset)
    begin = perf_counter()
    flow = ChatStream()
    status = backend = queue = code = None
    body = {
        "model": MODEL, "messages": job.messages, "stream": True,
        "stream_options": {"include_usage": True}, "max_tokens": job.tokens,
        "min_tokens": min(job.tokens, 64), "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if job.target == 261888:
        body.update(min_tokens=job.tokens, ignore_eos=True)
    body.update(options or {})
    headers = {"Authorization": "Bearer " + keys[job.user]}

    def record(error):
        return {
            **flow.stats(begin), "user": job.user, "task": job.label, "arrival_s": job.offset,
            "input_target": job.target, "output_budget": job.tokens,
            "status": status, "error": error or flow.error, "backend": backend,
            "queue_ms": float(queue) if queue is not None else None,
            "evidence": compare_evidence(flow.answer, job.evidence) if job.evidence else None,
        }

    try:
        async with client.stream("POST", "/chat/completions", headers=headers, json=body) as response:
            status = response.status_code
            backend = response.headers.get("x-qwen-backend")
            queue = response.headers.get("x-qwen-queue-ms")
            if status != 200:
                await response.aread()
                code = response.json().get("error", {}).get("code")
            else:
                async for line in response.aiter_lines():
                    flow.feed(line)
    except asyncio.CancelledError:
        if cancelled is not None:
            cancelled.append(record("cancelled"))
        raise
    except (httpx.HTTPError, ValueError) as exc:
        code = type(exc).__name__
    return record(code), flow


async def collect_metrics(client, manifest, *, detailed=False):
    async def metrics(node):
        try:
            response = await client.get(node["url"] + "/metrics")
            response.raise_for_status()
            values, buckets = parse_metrics(response.text)
            return node["name"], (values, buckets) if detailed else common_gauges(values) | {
                name: values[f"vllm:{name}"] for name in METRICS[3:] if f"vllm:{name}" in values
            } | {
                name: value for name, value in values.items()
                if name.startswith("sglang:") and name.endswith("_total")
            }
        except httpx.HTTPError:
            return node["name"], ({}, {}) if detailed else {}
    return dict(await asyncio.gather(*(metrics(n) for n in manifest["backends"])))


async def sample(cluster, manifest, backend, stop, output, *, check=None, utilization=None):
    gpus = [gpu for node in manifest["nodes"] for gpu in node["service"]["gpus"]]
    while not stop.is_set():
        state = cluster.overview()
        if check is not None:
            check(state)
        gpu = await asyncio.to_thread(gpu_info)
        peak = output.setdefault("peak", {})
        for key in ("running", "queued"):
            peak[key] = max(peak.get(key, 0), state.get(key, 0))
        for index in gpus:
            row = peak.setdefault("gpus", {}).setdefault(index, {})
            row["memory_mib"] = max(row.get("memory_mib", 0), int(gpu[index][1]))
            row["utilization"] = max(row.get("utilization", 0), int(gpu[index][3]))
            if utilization is not None:
                utilization.setdefault(index, []).append(int(gpu[index][3]))
        for name, values in (await collect_metrics(backend, manifest)).items():
            row = peak.setdefault("backends", {}).setdefault(name, {})
            for metric in METRICS[:3]:
                if metric in values:
                    row[metric] = max(row.get(metric, 0), values[metric])
        try:
            await asyncio.wait_for(stop.wait(), 1)
        except TimeoutError:
            pass


def summary(rows, elapsed):
    good = [r for r in rows if r["status"] == 200 and not r["error"] and r["output"]]
    report = {
        "users": len({r["user"] for r in rows}), "requests": len(rows), "successful": len(good),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "errors": dict(Counter(r["error"] for r in rows if r["error"])),
        "by_backend": dict(Counter(r["backend"] for r in good)),
        "by_user": dict(Counter(r["user"] for r in good)),
        "batch_elapsed_s": elapsed, "output_tokens_per_s": sum(r["output"] for r in good) / elapsed,
        "cached_tokens": sum((r["cached"] or 0) for r in good),
    }
    for field in ("ttft_s", "tpot_ms", "queue_ms", "elapsed_s"):
        values = [r[field] for r in good if r[field] is not None]
        report[field] = {f"p{q}": quantile(values, q / 100) for q in (50, 95)}
    return report


async def suite(args):
    cluster = Cluster(args.config)
    manifest = cluster.manifest()
    if not manifest or not cluster.overview()["gateway_running"]:
        raise ValueError("先启动共享服务")
    accounts = json.loads(args.keys.read_text())
    keys = [account["key"] for account in accounts]
    if len(set(keys)) < 15:
        raise ValueError("--keys 需要 15 个独立用户的密钥")
    gateway = manifest["gateway"]
    url = f"http://{gateway['host']}:{gateway['port']}/v1"
    model_path = ROOT / manifest["nodes"][0]["service"]["model"]
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    source = "\n".join(
        f"def analyze_record_{i}(rows):\n    return sum(row['value'] for row in rows if row['kind'] == 'case_{i}')"
        for i in range(14000)
    )
    corpus = tokenizer.encode(source, add_special_tokens=False, verbose=False)
    workloads = make_workloads(tokenizer, corpus, args.scenario or SCENARIOS)
    upstream_key = Path(manifest["upstream_key"]).read_text().strip()
    async with httpx.AsyncClient(base_url=url, timeout=args.timeout, trust_env=False) as client, \
            httpx.AsyncClient(timeout=2, headers={"Authorization": "Bearer " + upstream_key},
                              trust_env=False) as backend:
        for name, jobs in workloads.items():
            stop = asyncio.Event()
            observed = {}
            before = await collect_metrics(backend, manifest)
            admission = cluster.overview()
            sampler = asyncio.create_task(sample(cluster, manifest, backend, stop, observed))
            start = perf_counter()
            try:
                if name == "rounds":
                    first, flow = await generate(client, keys, jobs[0])
                    follow = jobs[0].messages + [
                        {"role": "assistant", "content": flow.answer or "Archived."},
                        {"role": "user", "content": "Review the archive and explain the verification in eight steps."},
                    ]
                    second, _ = await generate(client, keys, Job(0, "u0-round2", None, 0, follow, 128, {}))
                    other, _ = await generate(client, keys, jobs[1])
                    repeated, _ = await generate(client, keys, jobs[0])
                    rows = [first, second, other, repeated | {"task": "u0-hot-repeat"}]
                else:
                    rows = [row for row, _ in await asyncio.gather(*(generate(client, keys, job) for job in jobs))]
                elapsed = perf_counter() - start
            finally:
                stop.set()
                await sampler
            after = await collect_metrics(backend, manifest)
            state = cluster.overview()
            output = {
                "at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "profile": manifest["profile"], "scenario": name, "results": rows,
                "summary": summary(rows, elapsed), "stats": observed,
                "affinity_enabled": gateway["affinity-seconds"] > 0,
                "affinity_hits": state.get("affinity_hits", 0) - admission.get("affinity_hits", 0),
                "affinity_spillovers": state.get("affinity_spillovers", 0) - admission.get("affinity_spillovers", 0),
                "counter_delta": {
                    node: {metric: value - before[node].get(metric, 0)
                           for metric, value in counts.items() if metric.endswith("_total")}
                    for node, counts in after.items()
                },
            }
            print(manifest["profile"], name, json.dumps(output["summary"], ensure_ascii=False), flush=True)
            with args.output.open("a") as target:
                target.write(json.dumps(output, ensure_ascii=False) + "\n")


def main(argv):
    parser = argparse.ArgumentParser(prog="bench_qwen_api.py multi", description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--keys", type=Path, required=True, help="权限为 0600 的 15 用户测试密钥 JSON 数组")
    parser.add_argument("--scenario", action="append", help="可重复指定场景名")
    parser.add_argument("--workload", type=Path, help="长输出和多轮任务的 YAML")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=650)
    args = parser.parse_args(argv)
    if args.keys.stat().st_mode & 0o077:
        parser.error("密钥文件权限须为 0600")
    if args.workload:
        from bench_qwen_workload import run_workload

        asyncio.run(run_workload(args))
    else:
        if unknown := set(args.scenario or ()) - set(SCENARIOS):
            parser.error(f"未知场景 {', '.join(sorted(unknown))}")
        asyncio.run(suite(args))
