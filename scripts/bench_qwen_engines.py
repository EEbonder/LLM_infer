"""在隔离的 tmux 实例中配对执行 Qwen 基准，保留逐组结果。"""

import argparse
from contextlib import closing, contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
from time import monotonic, sleep

import httpx
import yaml

from qwen_cluster import CONFIG as CLUSTER_CONFIG, Cluster, locked
from qwen_service import (
    LONG_OVERLAY, ROOT, TMUX, Service, api_key, base_url, check_api,
    compute_processes, gpu_info, load_config, model_name, process_tree,
)


MATRIX = ROOT / "configs/experiments/qwen-engines.yaml"
SCRIPTS = ROOT / "scripts"


def sglang_args(cfg: dict, model_path: str) -> list[str]:
    engine = cfg["engine"]
    native = cfg["sglang"]
    graph = engine.get("compilation-config", {}).get("cudagraph_mode")
    chunk = native.get("chunk", engine["max-num-batched-tokens"])
    flags = {
        "model-path": model_path, "served-model-name": model_name(cfg),
        "host": engine["host"], "port": engine["port"], "tp-size": engine["tensor-parallel-size"],
        "context-length": engine["max-model-len"], "dtype": "bfloat16", "kv-cache-dtype": "bfloat16",
        "mamba-ssm-dtype": "float32", "mamba-radix-cache-strategy": "extra_buffer",
        "attention-backend": native["attention"], "linear-attn-backend": "triton",
        "mem-fraction-static": native["mem-fraction-static"],
        "max-running-requests": engine["max-num-seqs"],
        "max-queued-requests": engine["max-num-queued-reqs"] - engine["max-num-seqs"],
        "chunked-prefill-size": chunk, "max-prefill-tokens": engine["max-num-batched-tokens"],
        "cuda-graph-backend-decode": "disabled" if engine["enforce-eager"] else "full",
        "cuda-graph-backend-prefill": "breakable" if graph == "FULL_AND_PIECEWISE" else "disabled",
        "cuda-graph-max-bs-decode": engine["max-num-seqs"],
        "stream-interval": 1, "reasoning-parser": "qwen3", "tool-call-parser": "qwen3_coder",
        "default-chat-template-kwargs": json.dumps(engine["default-chat-template-kwargs"]),
    }
    if spec := engine.get("speculative-config"):
        draft = spec["num_speculative_tokens"]
        flags.update({"speculative-algorithm": "EAGLE", "speculative-num-steps": draft,
                      "speculative-eagle-topk": 1, "speculative-num-draft-tokens": draft + 1})
    if override := engine.get("hf-overrides"):
        flags["json-model-override-args"] = json.dumps(override)
    switches = [
        "--enable-cache-report", "--enable-metrics",
    ]
    if engine.get("disable-custom-all-reduce"):
        switches.append("--disable-custom-all-reduce")
    if native.get("mixed-chunk", not spec):
        switches.append("--enable-mixed-chunk")
    return [arg for k, v in flags.items() for arg in (f"--{k}", str(v))] + switches


def launch_sglang(snapshot: Path):
    saved = json.loads(snapshot.read_text())
    cfg = saved["config"]
    toolchain = Path(cfg["sglang"]["host-toolchain"])
    cxx = str(toolchain / "x86_64-conda-linux-gnu-g++")
    # 此节点的 CUDA PCI 顺序已核对为 nvidia-smi 序号。SGLang 的
    # custom all-reduce 需要数字设备序号。
    os.environ.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=",".join(map(str, cfg["service"]["gpus"])),
        CC=str(toolchain / "x86_64-conda-linux-gnu-gcc"),
        CXX=cxx,
        NVCC_CCBIN=cxx,
    )
    # A100 Marlin JIT 使用本机 CUDA 13.0 和支持 C++20 的 GCC。
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    os.environ["PATH"] = os.path.join(os.environ["CUDA_HOME"], "bin") + os.pathsep + os.environ["PATH"]
    os.environ.setdefault("SGLANG_RUST_BUILD_MODE", "never")
    # 网关用短时限检查 /health。生成烟测另行验证调度器。
    os.environ.setdefault("SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION", "0")
    if output_limit := cfg["engine"].get("override-generation-config", {}).get("max_new_tokens"):
        os.environ["SGLANG_MAX_NEW_TOKENS_LIMIT"] = str(output_limit)
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    args = sglang_args(cfg, saved["model"])
    load_plugins()
    try:
        run_server(prepare_server_args(args + ["--api-key", api_key(cfg)]))
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


def experiment_config(args, backend: str, name: str, profile: dict, matrix: dict) -> dict:
    cfg = load_config(overlay=LONG_OVERLAY if profile.get("million") else None,
                      mode="eager" if profile.get("graph") == "eager" else None)
    groups = profile.get("workers") or [profile["gpus"]]
    label = f"{backend}-{name}"
    service, engine = cfg["service"], cfg["engine"]
    service.update(name=f"qwen-engines-{args.run_dir.name.rsplit('.', 1)[-1]}-{label}",
                   gpus=groups[0], profile="1M" if profile.get("million") else "Engine comparison",
                   **{"key-file": str(args.run_dir / "api.key")})
    engine.update(host="127.0.0.1", port=matrix["ports"]["direct"], **{"tensor-parallel-size": len(groups[0])})
    if profile.get("graph") == "piecewise":
        engine["compilation-config"]["cudagraph_mode"] = "FULL_AND_PIECEWISE"
    if chunk := profile.get("chunk"):
        engine["long-prefill-token-threshold"] = chunk
    if draft := profile.get("draft"):
        engine["speculative-config"] = {"method": "mtp", "num_speculative_tokens": draft}
    if backend == "sglang":
        service.update(backend=backend, **{"engine-executable": matrix["sglang-python"]})
        memory_fraction = args.sglang_mem if args.sglang_mem is not None else profile.get("sglang-mem", 0.75)
        cfg["sglang"] = {"attention": args.sglang_attention, "mem-fraction-static": memory_fraction,
                         "host-toolchain": matrix["sglang-host-toolchain"],
                         **({"chunk": chunk} if chunk else {})}
        if profile.get("mixed-chunk"):
            cfg["sglang"]["mixed-chunk"] = True
        cfg.setdefault("engine-env", {})["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] = "1"
    return cfg


def wait_free(gpus: list[int]):
    devices = gpu_info()
    selected = {devices[gpu][0] for gpu in gpus}
    while selected.intersection(uuid for uuid, _, _ in compute_processes()):
        print(f"等待 GPU {gpus} 上的计算进程退出", flush=True)
        sleep(60)


def wait_ready(service: Service, timeout: int):
    deadline = monotonic() + timeout
    while monotonic() < deadline and service.running():
        try:
            check_api(service.active_config())
            return
        except (httpx.HTTPError, ValueError):
            sleep(3)
    raise RuntimeError(f"{service.name} 未就绪，检查该实验实例日志")


def stop_direct(service: Service):
    if service.cfg["service"].get("backend") != "sglang" or not service.running():
        service.stop()
        return
    pane = subprocess.run(TMUX + ["list-panes", "-t", service.target, "-F", "#{pane_pid}"],
                          capture_output=True, text=True, check=True)
    pid = int(pane.stdout.strip())
    workers = process_tree(pid)
    # 只通知 API 父进程，让 SGLang 排空并关闭 worker。终端 Ctrl+C 会同时中断子进程。
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = monotonic() + 100
    while monotonic() < deadline:
        if not service.running() and not workers.intersection(pid for _, pid, _ in compute_processes()):
            run = service.last_run()
            run["stopped"] = True
            service.save_run(run)
            print(f"{service.name} 已停止，推理进程已释放 GPU", flush=True)
            return
        sleep(0.5)
    raise RuntimeError(f"{service.name} 尚未释放 GPU，检查实验日志")


@contextmanager
def direct(cfg: dict, timeout: int):
    service = Service(cfg)
    service.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = service.directory.parent / "control.lock"
    owned = False
    try:
        if not service.running():
            wait_free(cfg["service"]["gpus"])
            with locked(lock):
                service.start()
        else:
            current = service.active_config()
            service_fields = ("gpus", "key-file", "backend")
            if current["engine"] != cfg["engine"] or any(
                current["service"].get(key) != cfg["service"].get(key) for key in service_fields
            ):
                raise ValueError("运行中的实验实例与所选配置不同")
        owned = True
        wait_ready(service, timeout)
        yield service.active_config()
    finally:
        if owned:
            with locked(lock):
                stop_direct(service)


@contextmanager
def shared(cfg: dict, config: Path, groups: list[list[int]], matrix: dict):
    cluster_cfg = yaml.safe_load(CLUSTER_CONFIG.read_text())
    cluster_cfg.update(name=cfg["service"]["name"], **{
        "models": {model_name(cfg): str(config)}, "default-profile": "benchmark",
        "profiles": {"benchmark": {model_name(cfg): groups}},
        "backend-port-start": matrix["ports"]["worker"], "startup-timeout": matrix["startup-timeout"],
    })
    cluster_cfg["gateway"]["port"] = matrix["ports"]["gateway"]
    config = config.with_suffix(".cluster.yaml")
    config.write_text(yaml.safe_dump(cluster_cfg))
    cluster = Cluster(config)
    wait_free([gpu for group in groups for gpu in group])
    cluster.start("benchmark")
    try:
        keys = cluster.runtime / "benchmark-keys.json"
        if not keys.exists():
            accounts = cluster.accounts()
            with closing(accounts.db):
                values = [{"name": f"bench-{i}", "key": accounts.add(f"bench-{i}", 4 if i == 0 else 3)}
                          for i in range(15)]
            keys.write_text(json.dumps(values))
        yield config, keys
    finally:
        cluster.stop()


def run_case(args, label: str, case: str, spec: dict, config: Path, gateway, default_timeout: int):
    key = f"{label}-{case}"
    finished = args.run_dir / f"{key}.status.json"
    if finished.is_file():
        return
    raw = args.run_dir / f"{key}.jsonl"
    if raw.exists():
        # 断开或取消前留下的样本单独纳入原始结果。
        raw.rename(raw.with_suffix(f".{datetime.now():%H%M%S}.partial.jsonl"))
    kind = spec.get("kind", "api")
    clauses = spec.get("args", [])
    timeout = spec.get("timeout", default_timeout)
    env = os.environ.copy()
    if kind in ("smoke", "scheduler", "gateway-smoke"):
        command = ["smoke_qwen_api.py", "--config", str(config)]
        if kind == "scheduler":
            command.append("--scheduler")
        if gateway is not None:
            cluster_config, keys = gateway
            port = Cluster(cluster_config).cfg["gateway"]["port"]
            command += ["--gateway", f"http://127.0.0.1:{port}/v1"]
            env["QWEN_REMOTE_API_KEY"] = json.loads(keys.read_text())[0]["key"]
    elif kind in ("multi", "workload"):
        cluster_config, keys = gateway
        command = ["bench_qwen_api.py", "multi", "--config", str(cluster_config), "--keys", str(keys),
                   "--scenario", case, "--output", str(raw)]
        if kind == "workload":
            command += ["--workload", str(ROOT / "configs/bench-long.yaml")]
    elif kind == "dsh":
        command = ["bench_qwen_dsh.py", "--config", str(config), "--label", label, "--output", str(raw),
                   "--timeout", str(timeout - 60)]
    else:
        command = ["bench_qwen_api.py", "--config", str(config), "--label", label, "--output", str(raw)]
    print(f"{datetime.now():%H:%M:%S} {label} 开始 {case}", flush=True)
    start = monotonic()
    with (args.run_dir / f"{key}.out").open("w") as log:
        cmd = ["timeout", "-k", "20s", str(timeout), sys.executable, "-Bu", str(SCRIPTS / command[0])]
        result = subprocess.run(cmd + command[1:] + clauses, env=env, stdout=log, stderr=subprocess.STDOUT)
    records = len(raw.read_text().splitlines()) if raw.exists() else 0
    finished.write_text(json.dumps({"profile": label, "case": case, "exit": result.returncode,
                                    "rows": records, "elapsed_s": round(monotonic() - start, 3)}))
    print(f"{datetime.now():%H:%M:%S} {label} 完成 {case} · 记录 {records} · 退出 {result.returncode}", flush=True)


def run_profile(args, backend: str, name: str, profile: dict, matrix: dict):
    label = f"{backend}-{name}"
    cases = {case: spec for suite in profile["suites"] for case, spec in matrix["suites"][suite].items()
             if not args.case or case in args.case}
    if not cases or all((args.run_dir / f"{label}-{case}.status.json").is_file() for case in cases):
        return
    cfg = experiment_config(args, backend, name, profile, matrix)
    path = args.run_dir / f"{label}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    groups = profile.get("workers")
    if groups:
        with shared(cfg, path, groups, matrix) as gateway:
            for case, spec in cases.items():
                run_case(args, label, case, spec, path, gateway, matrix["case-timeout"])
    else:
        with direct(cfg, matrix["startup-timeout"]):
            for case, spec in cases.items():
                run_case(args, label, case, spec, path, None, matrix["case-timeout"])


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=MATRIX)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("vllm", "sglang"), action="append",
                        help="默认补测 SGLang，可重复指定引擎")
    parser.add_argument("--profile", action="append")
    parser.add_argument("--case", action="append")
    parser.add_argument("--sglang-attention", choices=("flashinfer", "triton"), default="flashinfer")
    parser.add_argument("--sglang-mem", type=float, help="覆盖 SGLang 静态显存比例")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    matrix = yaml.safe_load(args.matrix.read_text())
    names = args.profile or list(matrix["profiles"])
    if unknown := set(names) - set(matrix["profiles"]):
        parser.error(f"未知实验配置 {sorted(unknown)}")
    selected_cases = {case for name in names for suite in matrix["profiles"][name]["suites"]
                      for case in matrix["suites"][suite]}
    if unknown := set(args.case or ()) - selected_cases:
        parser.error(f"所选配置没有用例 {sorted(unknown)}")
    backends = args.backend or ("sglang",)
    if args.dry_run:
        for name in names:
            for backend in backends:
                profile = matrix["profiles"][name]
                cfg = experiment_config(args, backend, name, profile, matrix)
                launch = sglang_args(cfg, str(ROOT / cfg["service"]["model"])) if backend == "sglang" else []
                print(backend, name, profile.get("workers", cfg["service"]["gpus"]), shlex.join(launch))
        return 0
    if args.run_dir.stat().st_mode & 0o077:
        parser.error("实验目录需为用户私有")
    with locked(args.run_dir / "matrix.lock"):
        for name in names:
            for backend in backends:
                label = f"{backend}-{name}"
                try:
                    run_profile(args, backend, name, matrix["profiles"][name], matrix)
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                    # 故障样本保留，后续配置仍可运行。
                    print(f"{label} 启动或运行失败 · {type(exc).__name__}", file=sys.stderr, flush=True)
                    (args.run_dir / f"{label}.failure.json").write_text(
                        json.dumps({"profile": label, "error": type(exc).__name__}))
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["_sglang"]:
        launch_sglang(Path(sys.argv[2]))
    else:
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        sys.exit(main())
