"""通过引擎的 Worker Profiling 接口抓取短窗口 CUDA Graph Node Trace。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
from time import monotonic, sleep
from uuid import uuid4

import httpx

from bench_qwen_api import load_tokenizer, request
from bench_qwen_engines import wait_ready
from bench_qwen_profiling import prepare_case, profiling_config, require_free, valid
from profile_qwen_mtp import instrument_environment
from qwen_cluster import locked, port_free
from qwen_service import ROOT, TMUX, Service, api_client, compute_processes, engine_executable, process_tree


def nsys_path() -> str:
    return shutil.which("nsys") or "/usr/local/cuda/bin/nsys"


def profiler_command(args, directory: Path, session: str, engine: Path) -> list[str]:
    end_mode = f"repeat-shutdown:{len(args.input_tokens)}" if len(args.input_tokens) > 1 else "stop-shutdown"
    return [
        args.nsys, "profile", f"--session-new={session}", "--trace=cuda,nvtx",
        "--sample=none", "--cpuctxsw=none", "--cuda-graph-trace=node",
        "--capture-range=cudaProfilerApi", f"--capture-range-end={end_mode}",
        "--kill=none", f"--output={directory / 'capture'}", str(engine),
    ]


def service_pids(server: Service) -> set[int]:
    pane = subprocess.run(TMUX + ["list-panes", "-t", server.target, "-F", "#{pane_pid}"],
                          capture_output=True, text=True, check=False)
    return process_tree(int(pane.stdout.strip())) if pane.returncode == 0 else set()


def api_identity(pid: int) -> tuple[int, str] | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
    except FileNotFoundError:
        return None
    return (pid, fields[19]) if fields[0] != "Z" else None


def stop_traced_server(server: Service, child_pid: Path, control: Path, gpu_workers: dict[int, int],
                       api: tuple[int, str] | None) -> None:
    workers = service_pids(server)
    if api is None and child_pid.exists():
        pid = int(child_pid.read_text())
        if pid in workers:
            api = api_identity(pid)
    if api is not None and api_identity(api[0]) == api:
        # Nsight 可能在导出后将 API 移出 tmux 进程树，退出时仍核对启动时的进程身份。
        try:
            os.kill(api[0], signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = monotonic() + 45
        while api_identity(api[0]) == api and monotonic() < deadline:
            sleep(0.5)
    with locked(control):
        server.stop()
    deadline = monotonic() + 15
    while (workers | gpu_workers.keys()).intersection(pid for _, pid, _ in compute_processes()):
        if monotonic() >= deadline:
            raise RuntimeError(f"采集进程尚未释放 GPU，请检查 {server.directory}")
        sleep(0.5)
    engine = server.cfg["engine"]
    port_free(engine["host"], engine["port"])


@contextmanager
def traced_server(args, cfg: dict, directory: Path, session: str):
    executable = engine_executable(cfg)
    child = directory / "api-engine.sh"
    child_pid = directory / "api.pid"
    child.write_text(f'#!/bin/sh\numask 077\nprintf "%s\\n" "$$" > {shlex.quote(str(child_pid))}\n'
                     f'export PATH={shlex.quote(str(executable.parent))}:"$PATH"\n'
                     f'exec {shlex.quote(str(executable))} "$@"\n')
    child.chmod(0o700)
    command = profiler_command(args, directory, session, child)
    script = directory / "nsys-engine.sh"
    script.write_text(f'#!/bin/sh\numask 077\nexec {shlex.join(command)} "$@"\n')
    script.chmod(0o700)
    service, engine = cfg["service"], cfg["engine"]
    service.update(name=session, **{"engine-executable": str(script)})
    engine["port"] = args.port
    if args.backend == "vllm":
        engine["profiler-config"] = {"profiler": "cuda", "detailed_trace_annotation": True}
    env = cfg.setdefault("engine-env", {})
    if args.backend == "sglang":
        env["SGLANG_PROFILE_V2"] = "0"
    if args.backend == "sglang" or args.mtp_markers:
        instrument_environment(env, args.backend, directory, mtp=args.mtp_markers)
    server = Service(cfg)
    server.directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    control = server.directory.parent / "control.lock"
    with locked(control):
        require_free(service["gpus"])
        server.start()
    gpu_workers = {}
    api = None
    try:
        wait_ready(server, args.startup_timeout)
        saved = server.last_run()
        gpu_by_uuid = dict(zip(saved["gpus"], service["gpus"]))
        owned = service_pids(server)
        api_pid = int(child_pid.read_text())
        if api_pid not in owned or (api := api_identity(api_pid)) is None:
            raise RuntimeError(f"采集 API PID {api_pid} 不在实验会话进程树中")
        gpu_workers.update({pid: gpu_by_uuid[uuid] for uuid, pid, _ in compute_processes()
                            if pid in owned and uuid in gpu_by_uuid})
        yield shlex.join(command), saved["log"], gpu_workers
    finally:
        stop_traced_server(server, child_pid, control, gpu_workers, api)


def start_profile(cfg: dict, args, directory: Path) -> None:
    if args.backend == "vllm":
        body = {"delay_iterations": 1, "max_iterations": args.rounds}
    else:
        body = {"activities": ["CUDA_PROFILER"], "num_steps": args.rounds,
                "detailed_annotations": True, "output_dir": str(directory)}
    with api_client(cfg, timeout=30) as client:
        client.post("/start_profile", json=body).raise_for_status()


def nvlink_sample(gpus: list[int], chunks: int) -> dict:
    start = monotonic()
    try:
        output = subprocess.check_output(["nvidia-smi", "nvlink", "-i", ",".join(map(str, gpus)), "-gt", "d"],
                                         text=True, stderr=subprocess.PIPE, timeout=3)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"sse_chunks": chunks, "error": type(exc).__name__}
    rows = re.split(r"^GPU (\d+):.*\n", output, flags=re.MULTILINE)
    counts = {int(gpu): {f"{direction.lower()}_kib": sum(map(int, re.findall(rf"Data {direction}: (\d+) KiB", info)))
                         for direction in ("Tx", "Rx")}
              for gpu, info in zip(rows[1::2], rows[2::2])}
    return {"sse_chunks": chunks, "started_s": start, "elapsed_ms": (monotonic() - start) * 1000,
            "device_link_payload_cumulative": counts}


def trace_request(args, cfg: dict, tokenizer, target: int, directory: Path) -> dict:
    sample = prepare_case(tokenizer, target, args.output_tokens, args.seed)
    gpus = cfg["service"]["gpus"]
    profile = after = None
    with ThreadPoolExecutor(max_workers=2) as worker:
        def observe_and_start(chunks: int) -> dict:
            before = nvlink_sample(gpus, chunks)
            start_profile(cfg, args, directory)
            return before

        def on_chunk(chunks: int) -> None:
            nonlocal profile, after
            if chunks == args.skip_chunks:
                profile = worker.submit(observe_and_start, chunks)
            if chunks == args.skip_chunks + args.rounds + 8:
                after = worker.submit(nvlink_sample, gpus, chunks)

        result = request(cfg, sample.case, fill_output=True, output_tokens=args.output_tokens,
                         prompt_token_ids=sample.token_ids, sampling_seed=args.seed, on_chunk=on_chunk)
        if profile is None:
            raise RuntimeError(f"没有达到采集触发位置，HTTP 请求结果 {result}")
        nvlink = {"scope": "steady-stream host bracket; not aligned to CUDA capture boundaries",
                  "before": profile.result(), "after": after.result() if after is not None else None}
    if args.backend == "vllm":
        # Worker reaches its own limit, while AsyncLLM keeps the profile session open.
        with api_client(cfg, timeout=30) as client:
            client.post("/stop_profile").raise_for_status()
    return {"input_tokens": target, "input_sha256": sample.input_sha256, "request": result, "nvlink": nvlink}


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def trace_ranks(path: Path, gpus: list[int], gpu_workers: dict[int, int]) -> list[dict]:
    rank_by_gpu = {gpu: rank for rank, gpu in enumerate(gpus)}
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info('CUPTI_ACTIVITY_KIND_KERNEL')")}
        if not columns:
            return []
        graph_nodes = "SUM(CASE WHEN graphNodeId > 0 THEN 1 ELSE 0 END)" if "graphNodeId" in columns else "NULL"
        query = f"""SELECT deviceId, (globalPid >> 24) & 0xffffff, COUNT(*), {graph_nodes}
                    FROM CUPTI_ACTIVITY_KIND_KERNEL GROUP BY deviceId, globalPid ORDER BY deviceId"""
        return [dict(rank=rank_by_gpu.get(gpu_workers.get(pid)), gpu_id=gpu_workers.get(pid),
                     device_id=device, pid=pid, kernel_count=kernels, graph_node_kernel_count=nodes)
                for device, pid, kernels, nodes in db.execute(query)]


def record_capture(args, cfg: dict, row: dict, report: Path, command: str, engine_log: str,
                   gpu_workers: dict[int, int]) -> bool:
    directory = report.parent.parent / f"{args.backend}-{args.profile}-{row['input_tokens']}"
    directory.mkdir(mode=0o700)
    local_report = directory / "capture.nsys-rep"
    report.rename(local_report)
    local_report.chmod(0o600)
    sqlite = directory / "capture.sqlite"
    export = [args.nsys, "export", "--quiet=true", "--type=sqlite", f"--output={sqlite}", str(local_report)]
    subprocess.run(export, check=True, timeout=90)
    sqlite.chmod(0o600)
    engine, gpus = cfg["engine"], cfg["service"]["gpus"]
    ranks = trace_ranks(sqlite, gpus, gpu_workers)
    result = row["request"]
    passed = bool(valid(result, row["input_tokens"], args.output_tokens)
                  and {r["rank"] for r in ranks} == set(range(len(gpus)))
                  and all(r["graph_node_kernel_count"] for r in ranks))
    row.update(
        run_id=f"{args.run_dir.name}/{directory.name}", engine=args.backend, profile=args.profile,
        gpus=gpus, tp=len(gpus), mtp_depth=engine.get("speculative-config", {}).get("num_speculative_tokens", 0),
        graph_mode=engine.get("compilation-config", {}).get("cudagraph_mode"),
        seed=args.seed, output_budget=args.output_tokens, sample_rounds=args.rounds,
        capture_trigger_content_chunks=args.skip_chunks, mtp_markers=args.mtp_markers,
        ranks=ranks, trace_sqlite=sqlite.name, profile_scope="steady_decode_worker_cuda_profiler_api",
        command=command, engine_log=engine_log, validation_result=passed,
        trace_files={p.name: {"size_bytes": p.stat().st_size, "sha256": sha256(p)}
                     for p in (local_report, sqlite)},
    )
    (directory / "capture.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
    print(f"{directory.name} · {len(ranks)} 个 Worker · 采集{'通过' if passed else '需检查'}", flush=True)
    return passed


def main() -> int:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="服务器上的私有原始 Trace 目录")
    parser.add_argument("--backend", choices=("vllm", "sglang"), required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--input-tokens", type=int, action="append", required=True)
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1947)
    parser.add_argument("--skip-chunks", type=int, default=24)
    parser.add_argument("--rounds", type=int, choices=range(20, 51), default=30, metavar="20–50")
    parser.add_argument("--port", type=int, help="覆盖矩阵配置中的 Trace 回环端口")
    parser.add_argument("--startup-timeout", type=int, default=1200)
    parser.add_argument("--nsys", default=nsys_path())
    parser.add_argument("--mtp-markers", action="store_true", help="启用隔离的 MTP NVTX 阶段标记")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    if args.run_dir.is_relative_to(ROOT) or args.run_dir.stat().st_mode & 0o077:
        parser.error("请选项目目录之外、权限为 700 的 Trace 目录")
    if args.skip_chunks < 1 or len(set(args.input_tokens)) != len(args.input_tokens):
        parser.error("触发位置必须为正，输入长度不能重复")
    cfg = profiling_config(args.run_dir, args.backend, args.profile, trace=True)
    engine, gpus = cfg["engine"], cfg["service"]["gpus"]
    args.port = args.port or engine["port"]
    if gpus not in ([0], [0, 1], [0, 1, 2, 3]) or engine["host"] != "127.0.0.1":
        parser.error("采集限定回环地址及 GPU 0–3 的固定 TP 拓扑")
    if engine.get("enforce-eager"):
        parser.error("此采集入口要求 CUDA Graph，用普通基准完成 Eager 对照")
    if any(n < 1024 or n + args.output_tokens > engine["max-model-len"] for n in args.input_tokens):
        parser.error("输入至少 1024 tokens，总长度须在模型窗口内")
    draft = engine.get("speculative-config", {}).get("num_speculative_tokens", 0)
    if args.output_tokens < (draft + 1) * (args.rounds + args.skip_chunks + 8):
        parser.error("输出预算不够覆盖触发位置和选定轮次")
    if any((args.run_dir / f"{args.backend}-{args.profile}-{n}").exists() for n in args.input_tokens):
        parser.error("采集结果目录已存在，请使用独立目录保存新的运行")
    subprocess.run([args.nsys, "--version"], check=True, timeout=15)
    tokenizer = load_tokenizer(cfg)
    session = f"qwen-trace-{args.backend}-{uuid4().hex[:8]}"
    directory = args.run_dir / session
    directory.mkdir(mode=0o700)
    rows = []
    error = None
    with locked(args.run_dir / "matrix.lock"), traced_server(args, cfg, directory, session) as trace:
        for target in args.input_tokens:
            print(f"{args.backend}-{args.profile} / {target} tokens · 等待预填充与稳态采集", flush=True)
            try:
                warmup = prepare_case(tokenizer, target, args.output_tokens, args.seed - 1)
                warm = request(cfg, warmup.case, fill_output=True, output_tokens=64,
                               prompt_token_ids=warmup.token_ids, sampling_seed=args.seed - 1)
                if not (warm["done"] and warm["status"] == 200 and warm["input"] == target and warm["output"] == 64):
                    raise RuntimeError(f"预热失败 {warm}")
                rows.append(trace_request(args, cfg, tokenizer, target, directory) | {"warmup_output_tokens": 64})
                (directory / "requests.json").write_text(json.dumps(rows, indent=2) + "\n")
            except (RuntimeError, ValueError, OSError, httpx.HTTPError) as exc:
                error = exc
                break
    reports = sorted(directory.glob("capture*.nsys-rep"),
                     key=lambda path: int(re.search(r"\d+$", path.stem)[0]) if re.search(r"\d+$", path.stem) else 0)
    command, engine_log, gpu_workers = trace
    if len(reports) != len(rows):
        raise RuntimeError(f"请求记录与 Nsight 报告数量不符，保留现场 {directory}，启动日志 {engine_log}")
    outcomes = [record_capture(args, cfg, row, report, command, engine_log, gpu_workers)
                for row, report in zip(rows, reports)]
    if error:
        raise error
    return 0 if outcomes and all(outcomes) else 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sys.exit(main())
