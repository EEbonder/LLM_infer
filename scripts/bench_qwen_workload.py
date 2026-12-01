"""配置化长输出任务，复用共享网关的流式基准。"""

import ast
import asyncio
from collections import Counter
from contextlib import closing
from datetime import datetime
from hashlib import blake2s
import json
from pathlib import Path
import re
import sqlite3
from statistics import median
from time import perf_counter

import httpx
import yaml
from bench_qwen_api import load_tokenizer, make_case, quantile, summarize_engine, token_length
from bench_qwen_multi import Job, collect_metrics, generate, sample
from qwen_cluster import Cluster
from qwen_service import model_name
from smoke_qwen_api import TOOL


COMPLETE = "DELIVERY_COMPLETE"
SOURCE = re.compile(r"```(?:python|py)[^\S\n]*\n(.*?)\n[ \t]*```", re.DOTALL | re.IGNORECASE)
DECISIONS = re.compile(r"\b(CASE-\d{3})\s*:\s*(APPROVE|REVIEW|HOLD|QUARANTINE)\b")


def archive(tokenizer, largest):
    labs = ("spectra", "ecology", "timing", "transport", "imaging", "survey")
    states = ("ready", "duplicate", "pending", "quarantine", "verified")
    text = "".join(
        f"\n# Dataset {labs[i % len(labs)]}, record LAB-{i:05d}. "
        f"Source manifest v{1 + i % 4}, state {states[(i * 19 // 7) % len(states)]}.\n"
        f"def validate_{i:05d}(record):\n"
        f"    path = record['relative_path']\n"
        f"    return path.startswith('cohort-{i % 23}/') and record['sha256'] != '{i * 227:012x}'\n"
        for i in range(largest // 45 + 500)
    )
    return tokenizer.encode(text, add_special_tokens=False, verbose=False)


def validate_budget(input_tokens: int, budget: int, window: int, output_cap: int):
    if input_tokens <= 0 or budget <= 0 or input_tokens + budget > window or budget > output_cap:
        raise ValueError(f"输入 {input_tokens} 与输出预算 {budget} 超出窗口或输出上限 ({window}/{output_cap})")


def validate_delivery(answer, task, evidence, expected_decisions=None):
    headings = [line.lstrip("# *").strip().casefold() for line in answer.splitlines() if line.startswith("#")]
    missing_sections = [section for section in task["sections"]
                        if not any(section.casefold() in title for title in headings)]
    names = set()
    bad_blocks = 0
    blocks = SOURCE.findall(answer)
    if task.get("functions"):
        for source in blocks:
            try:
                tree = compile(source, "<generated>", "exec", flags=ast.PyCF_ONLY_AST)
                compile(tree, "<generated>", "exec")
            except (SyntaxError, ValueError, TypeError):
                bad_blocks += 1
                continue
            names.update(node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))
    missing_functions = sorted(set(task.get("functions", [])) - names)
    marker = answer.rstrip().endswith(COMPLETE)
    expected = expected_decisions or {}
    decisions = dict(DECISIONS.findall(answer))
    correct = sum(decisions.get(key) == value for key, value in expected.items())
    return {
        "evidence": bool(evidence), "complete_marker": marker, "missing_sections": missing_sections,
        "code_blocks": len(blocks), "invalid_code_blocks": bad_blocks, "missing_functions": missing_functions,
        **({"decision_cases": len(expected), "decision_cases_found": len(expected.keys() & decisions.keys()),
            "decision_cases_correct": correct} if expected else {}),
        "complete": bool(evidence and marker and not missing_sections and not missing_functions and not bad_blocks
                         and correct == len(expected)),
    }


def decision_ledger(count, seed):
    cases, expected = [], {}
    operations = ("rename", "merge", "reindex", "archive", "restore", "publish", "validate")
    for i in range(1, count + 1):
        uid = f"CASE-{i:03d}"
        consent = (i * 13 + seed) % 11 > 1
        digest = (i * 7 + seed) % 13 > 2
        collision = (i * 17 + seed) % 7 < 2
        operation = operations[(i + seed) % len(operations)]
        cases.append(f"{uid} {operation} cohort-{(i * 3 + seed) % 23:02d} files={2 + i % 63} "
                     f"consent={int(consent)} digest={int(digest)} collision={int(collision)}")
        if not consent:
            decision = "HOLD"
        elif not digest:
            decision = "QUARANTINE"
        elif collision:
            decision = "REVIEW"
        else:
            decision = "APPROVE"
        expected[uid] = decision
    instructions = (
        "Ticket decision contract, in precedence order. If consent is 0, HOLD. If digest is 0, "
        "QUARANTINE. If collision is 1, REVIEW. Otherwise APPROVE. Start each ticket with an "
        "exact line like CASE-001: APPROVE, using the computed decision. Cover each ticket in "
        "numeric order and do not abbreviate; its operation and file count are part of the case.\n"
    )
    return instructions + "\n".join(cases), expected


def prepare_delivery(tokenizer, corpus, task: dict, seed: int, effort):
    sections = ", ".join(task["sections"])
    functions = ", ".join(task.get("functions", []))
    instructions = (
        f"{task['instructions']} Checklist headings (use Markdown headings): {sections}. "
        f"{'Required Python function names: ' + functions + '. ' if functions else ''}"
        "Do not call any tools in this initial delivery. Use the codes as the first JSON object, "
        f"and put {COMPLETE} on the final line only when the delivery is complete."
    )
    expected_decisions = {}
    if count := task.get("decision_cases"):
        ledger, expected_decisions = decision_ledger(count, seed)
        instructions += "\n" + ledger
    reserve = max(1152, len(tokenizer.encode(instructions, add_special_tokens=False, verbose=False)) + 650)
    case = make_case(tokenizer, task["input"], seed, corpus, task["budget"],
                     task=instructions, effort=effort, reserve=reserve)
    return case, expected_decisions


def prepare_job(tokenizer, corpus, name, task, user, offset, effort):
    seed = int.from_bytes(blake2s(f"{name}:{user}".encode(), digest_size=4).digest(), "big")
    (messages, evidence, salt), expected_decisions = prepare_delivery(tokenizer, corpus, task, seed, effort)
    return Job(user, f"u{user}-{name}", task["input"], offset, messages, task["budget"], evidence), salt, expected_decisions


def samples(values, min_p95=20):
    if not values:
        return {"n": 0}
    result = {"n": len(values), "min": round(min(values), 4), "max": round(max(values), 4)}
    if len(values) > 1:
        result["p50"] = quantile(values, .50)
    if len(values) >= min_p95:
        result["p95"] = quantile(values, .95)
    return result


def healthy_request(row):
    return row["status"] == 200 and row["done"] and row["usage_reported"] and not row["error"]


def check_isolation(cluster, allowed, state, *, idle=False):
    if not state.get("gateway_running") or not state.get("backends") or any(
            not node["healthy"] for node in state["backends"]):
        raise RuntimeError("benchmark_backend_unavailable")
    db = cluster.runtime / "accounts.sqlite3"
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=2)) as conn:
        enabled = {name for name, in conn.execute("SELECT name FROM accounts WHERE enabled=1")}
    if enabled - allowed or set(state["by_user"]) - allowed:
        raise RuntimeError("benchmark_foreign_account")
    if idle and (state["running"] or state["queued"]):
        raise RuntimeError("benchmark_not_idle")


async def wait_idle(cluster, check):
    # 网关每两秒更新一次状态，上一组刚结束时等下一次快照。
    for _ in range(25):
        state = cluster.overview()
        check(state)
        if not (state["running"] or state["queued"]):
            return
        await asyncio.sleep(.25)
    raise RuntimeError("benchmark_not_idle")


async def measure(cluster, manifest, metrics, action, deadline, check, rows):
    await wait_idle(cluster, check)
    before = await collect_metrics(metrics, manifest, detailed=True)
    if any(not values for values, _ in before.values()):
        raise RuntimeError("benchmark_metrics_unavailable")
    stop = asyncio.Event()
    observed, utilization = {}, {}
    sampler = asyncio.create_task(sample(cluster, manifest, metrics, stop, observed, check=check,
                                        utilization=utilization))
    start = perf_counter()
    work = asyncio.create_task(asyncio.wait_for(action(), deadline))
    error = None
    try:
        done, _ = await asyncio.wait((work, sampler), return_when=asyncio.FIRST_COMPLETED)
        if sampler in done:
            sampler.result()
        await work
    except TimeoutError:
        error = "scenario_deadline"
    except ExceptionGroup as exc:
        error = "workload_" + type(exc.exceptions[0]).__name__
    except RuntimeError as exc:
        error = str(exc)
    finally:
        if not work.done():
            work.cancel()
        await asyncio.gather(work, return_exceptions=True)
        elapsed = perf_counter() - start
        stop.set()
        await asyncio.gather(sampler, return_exceptions=True)
    if any(row.get("error") == "cancelled" for row in rows):
        # 网关状态按健康检查周期刷新。取消时先确认它已归还活动席位。
        for _ in range(20):
            state = cluster.overview()
            if not state.get("running") and not state.get("queued"):
                break
            await asyncio.sleep(.25)
        observed["drained_after_cancel"] = not (state.get("running") or state.get("queued"))
    after = await collect_metrics(metrics, manifest, detailed=True)
    engines = {}
    for node, (values, buckets) in after.items():
        old_values, old_buckets = before[node]
        delta = {name: value - old_values.get(name, 0) for name, value in values.items()
                 if name.endswith(("_total", "_count", "_sum"))}
        tokens = delta.get("vllm:generation_tokens_total", delta.get("sglang:generation_tokens_total"))
        engines[node] = {
            "counters": {name: value for name, value in delta.items() if name.endswith("_total")},
            "histograms": summarize_engine(delta, old_buckets, buckets),
            "output_tokens_s": round(tokens / elapsed, 3) if tokens is not None else None,
        }
    observed["gpu_util_median_pct"] = {i: median(values) for i, values in utilization.items()}
    return elapsed, error, observed, engines


async def api_work(client, keys, job, salt, expected_decisions, task, spec, tokenizer, limits, rows, results,
                   *, model: str):
    is_workflow = spec.get("tool_round", False)
    effort = spec.get("effort")
    begin = perf_counter()
    options = {"model": model, "cache_salt": salt, "min_tokens": 0,
               "chat_template_kwargs": {"enable_thinking": bool(effort)}}
    if effort:
        options["chat_template_kwargs"]["reasoning_effort"] = effort
    if spec.get("force_output"):
        options.update(min_tokens=job.tokens, ignore_eos=True)

    async def request(unit, stage, **changes):
        row, flow = await generate(client, keys, unit, options=options | changes, cancelled=rows)
        row.update(stage=stage, source="http-sse", _gaps=flow.gaps)
        rows.append(row)
        return row, flow

    if "cancel_after" in spec:
        pending = asyncio.create_task(request(job, "cancellation", min_tokens=job.tokens, ignore_eos=True))
        try:
            await asyncio.sleep(spec["cancel_after"])
        finally:
            active = not pending.done()
            if active:
                pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        results.append({"user": job.user, "elapsed_s": perf_counter() - begin, "complete": active and pending.cancelled()})
        return

    delivery, flow = await request(job, "delivery")
    delivery["output_target"] = task["target"]
    delivery["effort"] = effort or "off"
    delivery["quality"] = await asyncio.to_thread(
        validate_delivery, flow.answer, task, delivery["evidence"], expected_decisions,
    )
    deliverable = delivery["quality"]["complete"]
    if spec.get("force_output"):
        deliverable = delivery["capacity_ok"] = bool(
            healthy_request(delivery) and delivery["evidence"]
            and delivery["input"] == job.target and delivery["output"] == job.tokens
            and delivery["finish_reason"] == "length"
        )
    completed_tool = None
    if is_workflow and healthy_request(delivery):
        filename = f"inventory_{job.user}.py"
        receipt = f"CHECK_{salt[:10].upper()}"
        history = job.messages + [
            {"role": "assistant", "content": flow.answer},
            {"role": "user", "content": f"First call fixture_check with file='{filename}'. After the tool "
             "returns, quote the exact receipt and explain two release checks for the reported failure."},
        ]
        tools = [TOOL]
        input_tokens = await asyncio.to_thread(token_length, tokenizer, history, tools, effort)
        validate_budget(input_tokens, 128, *limits)
        tool, tool_flow = await request(Job(job.user, job.label, None, 0, history, 128, {}),
                                         "tool-call", tools=tools, tool_choice="required")
        calls = list(tool_flow.calls.values())
        completed_tool = False
        if healthy_request(tool) and len(calls) == 1 and calls[0].get("id"):
            function = calls[0]["function"]
            try:
                parsed = json.loads(function["arguments"])
                verified = function["name"] == TOOL["function"]["name"] and parsed == {"file": filename}
            except ValueError:
                verified = False
            tool["tool_arguments_ok"] = verified
            if verified:
                history.extend((
                    {"role": "assistant", "content": None, "tool_calls": calls},
                    {"role": "tool", "tool_call_id": calls[0]["id"],
                     "content": f"{filename} passed syntax, failed collision-case regression. Receipt {receipt}."},
                ))
                # vLLM 在应用模板前将工具的 JSON 参数字符串解析成对象。
                template_call = calls[0] | {"function": function | {"arguments": parsed}}
                template_history = history[:-2] + [history[-2] | {"tool_calls": [template_call]}, history[-1]]
                input_tokens = await asyncio.to_thread(token_length, tokenizer, template_history, tools, effort)
                validate_budget(input_tokens, 1024, *limits)
                follow, after = await request(Job(job.user, job.label, None, 0, history, 1024, {}),
                                              "tool-result", tools=tools, tool_choice="none")
                follow["tool_receipt_ok"] = receipt in after.answer
                completed_tool = healthy_request(follow) and follow["tool_receipt_ok"]
    results.append({"user": job.user, "elapsed_s": round(perf_counter() - begin, 4),
                    "complete": healthy_request(delivery) and deliverable and completed_tool is not False,
                    "tool_round_complete": completed_tool})


def report_rows(rows, flows, elapsed):
    good = [row for row in rows if healthy_request(row)]
    report = {
        "requests": len(rows), "successful": len(good),
        "status_counts": dict(Counter(row.get("status") for row in rows)),
        "errors": dict(Counter(row["error"] for row in rows if row.get("error"))),
        "finish_reasons": dict(Counter(row["finish_reason"] for row in good)),
        "input_tokens": sum(row["input"] or 0 for row in good),
        "output_tokens": sum(row["output"] or 0 for row in good),
        "reasoning_tokens": sum(row.get("reasoning_tokens") or 0 for row in good),
        "reasoning_usage_samples": sum(row.get("reasoning_tokens") is not None for row in good),
        "cached_tokens": sum(row["cached"] or 0 for row in good),
        "batch_elapsed_s": round(elapsed, 4),
        "output_tokens_s": round(sum(row["output"] or 0 for row in good) / elapsed, 3),
        "workflow_s": samples([flow["elapsed_s"] for flow in flows]),
    }
    for field in ("ttft_s", "tpot_ms", "queue_ms", "elapsed_s"):
        report[field] = samples([row[field] for row in good if row.get(field) is not None])
    report["sse_gap_ms"] = samples([gap for row in good for gap in row.get("_gaps", [])])
    return report


async def run_workload(args):
    workload = yaml.safe_load(args.workload.read_text())
    cases, scenarios = workload["tasks"], workload["scenarios"]
    names = args.scenario or [name for name, scenario in scenarios.items() if not scenario.get("opt_in")]
    if unknown := set(names) - scenarios.keys():
        raise ValueError("未知场景 " + ", ".join(sorted(unknown)))
    accounts = json.loads(args.keys.read_text())
    keys = [user["key"] for user in accounts]
    users = {user["name"] for user in accounts}
    if len(users) != len(keys) or len(set(keys)) != len(keys):
        raise ValueError("每个基准用户必须独立")
    cluster = Cluster(args.config)
    manifest = cluster.manifest()
    if not manifest:
        raise ValueError("先启动目标共享服务")
    gateway = manifest["gateway"]
    worker = manifest["nodes"][0]
    model = model_name(worker)
    window = manifest["models"][model]
    engine = worker["engine"]
    cap = engine["override-generation-config"]["max_new_tokens"]
    for name in names:
        scenario = scenarios[name]
        jobs = len(scenario.get("jobs", [])) + scenario.get("dsh", 0)
        accounts_needed = min(jobs, 1) if scenario.get("single_account") else jobs
        if jobs > 6 or accounts_needed > len(keys):
            raise ValueError("场景最多六条任务，须准备对应的独立账号密钥")
        if "arrivals_s" in scenario:
            arrivals = scenario["arrivals_s"]
            if len(arrivals) != len(scenario["jobs"]) or any(delay < 0 for delay in arrivals):
                raise ValueError("到达时间应逐个对应 API 任务，且不小于 0")
        for key in scenario.get("jobs", []):
            validate_budget(cases[key]["input"], cases[key]["budget"], window, cap)
    check = lambda state, idle=False: check_isolation(cluster, users, state, idle=idle)
    check(cluster.overview(), idle=True)

    url = f"http://{gateway['host']}:{gateway['port']}/v1"
    tokenizer = load_tokenizer(worker)
    largest = max((cases[key]["input"] for name in names for key in scenarios[name].get("jobs", [])), default=8192)
    corpus = archive(tokenizer, largest)
    upstream_key = Path(manifest["upstream_key"]).read_text().strip()
    async with httpx.AsyncClient(base_url=url, timeout=args.timeout, trust_env=False) as client, \
            httpx.AsyncClient(timeout=2, headers={"Authorization": "Bearer " + upstream_key},
                              trust_env=False) as metrics:
        for name in names:
            spec = scenarios[name]
            normal = spec.get("jobs", [])
            native = spec.get("dsh", 0)
            scenario_keys = keys[:1] * (len(normal) + native) if spec.get("single_account") else keys
            account_count = len(set(scenario_keys[:len(normal) + native]))
            offsets = spec.get("arrivals_s", [index * .65 for index in range(len(normal))])
            jobs = [prepare_job(tokenizer, corpus, name, cases[key], index, offsets[index], spec.get("effort"))
                    for index, key in enumerate(normal)]
            rows, flows = [], []
            started_at = datetime.now().astimezone().isoformat(timespec="seconds")
            print(f"{name} 已开始（{account_count} 个账号，{len(normal) + native} 条任务）", flush=True)

            async def action():
                async with asyncio.TaskGroup() as group:
                    for (job, salt, ledger), key in zip(jobs, normal):
                        group.create_task(api_work(client, scenario_keys, job, salt, ledger, cases[key], spec,
                                                   tokenizer, (window, cap), rows, flows, model=model))
                    if native:
                        from bench_qwen_dsh import dsh_work

                        for user in range(len(jobs), len(jobs) + native):
                            group.create_task(dsh_work(url, scenario_keys[user], user, spec, rows, flows, cfg=worker))

            elapsed, error, stats, engine_stats = await measure(
                cluster, manifest, metrics, action, spec["deadline"], check, rows,
            )
            api_rows = [row for row in rows if row.get("source") != "dsh-sdk"]
            native_rows = [row for row in rows if row.get("source") == "dsh-sdk"]
            summary = report_rows(api_rows, flows, elapsed)
            native_gaps = [gap for row in native_rows for gap in row.get("_gaps", [])]
            for row in rows:
                if row.get("source") == "dsh-sdk":
                    row["chunk_gap_ms"] = samples(row.get("_gaps", []))
                row.pop("_gaps", None)
            data = {
                "scenario": name, "kind": "capacity" if spec.get("force_output") else "workload",
                "profile": manifest["profile"], "started_on": started_at, "model": model,
                "accounts": account_count,
                "worker_output_cap": cap, "gpus": [n["service"]["gpus"] for n in manifest["nodes"]],
                "summary": summary, "engine": engine_stats, "stats": stats,
                "requests": rows, "workflows": flows,
                "error": error,
            }
            if native_rows:
                data["dsh_sdk"] = {
                    "request_count": len(native_rows),
                    "usage_samples": sum(row["usage_reported"] for row in native_rows),
                    "input_tokens": sum(row["input"] or 0 for row in native_rows),
                    "output_tokens": sum(row["output"] or 0 for row in native_rows),
                    "cached_tokens": sum(row["cached"] or 0 for row in native_rows),
                    "ttft_s": samples([r["ttft_s"] for r in native_rows if r["ttft_s"] is not None]),
                    "tpot_ms": samples([r["tpot_ms"] for r in native_rows if r["tpot_ms"] is not None]),
                    "chunk_gap_ms": samples(native_gaps),
                }
            with args.output.open("a") as out:
                print(json.dumps(data, ensure_ascii=False), file=out)
            print(name, summary["status_counts"], "tokens", summary["output_tokens"],
                  "seconds", summary["batch_elapsed_s"], "error", error, flush=True)
            unexpected = [row for row in api_rows if not healthy_request(row) and row.get("error") != "cancelled"]
            if error or unexpected:
                raise RuntimeError(error or "benchmark_request_failed")
            if spec.get("force_output") and not all(
                    row["capacity_ok"] for row in api_rows if row["stage"] == "delivery"):
                raise RuntimeError("benchmark_capacity_mismatch")
