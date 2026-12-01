"""在固定 Token ID 和冷前缀下串行复测 Qwen Decode 与 MTP。"""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
from types import SimpleNamespace

import httpx
import yaml

from bench_qwen_api import load_tokenizer, make_case, request, run_group
from bench_qwen_engines import MATRIX, direct, experiment_config
from qwen_cluster import locked
from qwen_service import ROOT, Service, compute_processes, engine_executable, gpu_info


@dataclass(frozen=True)
class PreparedCase:
    case: tuple[list[dict], dict, str]
    token_ids: list[int]
    input_sha256: str

    @property
    def salt(self) -> str:
        return self.case[2]


@lru_cache(maxsize=1)
def archive(tokenizer):
    code = "".join(f"\ndef unit_{i}(source):\n    return source.get('case_{i*7919:08x}', '{i:06d}')\n"
                   for i in range((131072 + 14000) // 12))
    return tokenizer.encode(code, add_special_tokens=False, verbose=False)


def prepare_case(tokenizer, target: int, budget: int, seed: int) -> PreparedCase:
    case = make_case(tokenizer, target, seed, archive(tokenizer), budget)
    rendered = tokenizer.apply_chat_template(
        case[0], add_generation_prompt=True, tokenize=False, enable_thinking=False,
    )
    token_ids = tokenizer.encode(rendered, add_special_tokens=False, verbose=False)
    if len(token_ids) != target:
        raise ValueError(f"期望 {target} 个输入 tokens，实际得到 {len(token_ids)}")
    digest = sha256(json.dumps(token_ids, separators=(",", ":")).encode()).hexdigest()
    return PreparedCase(case, token_ids, digest)


def load_matrix():
    return yaml.safe_load(MATRIX.read_text())


def profiling_config(run_dir: Path, backend: str, profile: str, *, trace=False) -> dict:
    matrix = load_matrix()
    name, *suffixes = profile.split("-")
    tp = {"tp1": 1, "tp2": 2, "tp4": 4}.get(name)
    options = set(suffixes)
    if not tp or options - {"mtp1", "mtp3", "mtp5", "eager", "nccl", "triton", "flashinfer", "custom", "marked"}:
        raise ValueError(f"未知研究配置 {profile}，只支持 TP1、TP2、TP4 和已有消融选项")
    draft = next((int(option[3:]) for option in options if option.startswith("mtp")), 0)
    variant = {"gpus": list(range(tp)), "draft": draft, "graph": "eager" if "eager" in options else None}
    settings = SimpleNamespace(run_dir=run_dir, sglang_mem=None, sglang_attention=(
        "triton" if "triton" in options else "flashinfer"))
    matrix["ports"]["direct"] = matrix["profiling"]["ports"]["trace" if trace else "benchmark"]
    cfg = experiment_config(settings, backend, profile, variant, matrix)
    cfg["service"].update(profile="Operator profiling", **{"state-dir": str(run_dir / "services")})
    if "nccl" in options:
        cfg["engine"]["disable-custom-all-reduce"] = True
    if backend == "sglang" and "custom" in options:
        # 恢复 CUDA IPC JIT 的链接。驱动加载路径由系统维护，实验只写独立 JIT 缓存。
        link_path = (matrix["profiling"]["sglang-cuda-link-dir"], os.environ.get("LIBRARY_PATH"))
        cfg["engine-env"].update(LIBRARY_PATH=os.pathsep.join(filter(None, link_path)),
                                 SGLANG_JIT_CACHE_DIR=str(run_dir / "sglang-custom-jit"))
    if backend == "vllm":
        if "triton" in options:
            cfg["engine"]["attention-backend"] = "TRITON_ATTN"
        if "flashinfer" in options:
            cfg["engine"]["attention-backend"] = "FLASHINFER"
            # 只给此对照暴露已经安装的 nvcc、ninja 和宿主编译器。
            toolchain = Path(matrix["sglang-host-toolchain"])
            cxx = str(toolchain / "x86_64-conda-linux-gnu-g++")
            cfg.setdefault("engine-env", {}).update(
                CUDA_HOME="/usr/local/cuda", CC=str(toolchain / "x86_64-conda-linux-gnu-gcc"),
                CXX=cxx, NVCC_CCBIN=cxx,
                PATH=os.pathsep.join((str(engine_executable(cfg).parent), "/usr/local/cuda/bin", os.environ["PATH"])),
            )
    if "marked" in options:
        from profile_qwen_mtp import instrument_environment

        directory = run_dir / "services" / cfg["service"]["name"]
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        instrument_environment(cfg.setdefault("engine-env", {}), backend, directory, mtp=True)
    return cfg


def require_free(gpus):
    devices = gpu_info()
    selected = {devices[gpu][0] for gpu in gpus}
    if selected.intersection(uuid for uuid, _, _ in compute_processes()):
        raise RuntimeError(f"GPU {gpus} 已有计算进程")


def valid(sample, target, budget):
    return (sample["status"] == 200 and sample["done"] and not sample["error"] and
            sample["input"] == target and sample["output"] == budget and sample["evidence"] and
            sample["cached"] == 0 and sample["finish_reason"] == "length")


def gpu_clock_snapshot(gpus):
    properties = "index,clocks.gr,clocks.mem,power.draw,temperature.gpu"
    rows = subprocess.check_output([
        "nvidia-smi", "-i", ",".join(map(str, gpus)), f"--query-gpu={properties}",
        "--format=csv,noheader,nounits",
    ], text=True).splitlines()
    return [dict(zip(properties.split(","), row.split(", "))) for row in rows]


def append(path, row):
    with path.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def valid_seeds(rows, backend, profile, target, budget):
    key = (backend, profile, [target], [budget])
    return {row["seed"] for row in rows if row["pass"] and
            (row["backend"], row["profile"], row["targets"], row["output_budgets"]) == key}


def speculative_observation(row):
    request = row["requests"][0]
    if vllm := row.get("speculative"):
        rounds, proposed, accepted = (vllm[key] for key in ("drafts", "draft_tokens", "accepted_tokens"))
    elif sglang := request.get("sglang_speculative"):
        rounds, proposed, accepted = (sglang[key] for key in (
            "spec_verify_ct", "spec_num_proposed_drafts", "spec_num_correct_drafts"))
    else:
        return {}
    if not (rounds and proposed):
        return {}
    return {"verify_rounds": rounds, "draft_tokens": proposed, "accepted_drafts": accepted,
            "draft_acceptance": accepted / proposed, "mean_advance": request["output"] / rounds,
            "estimated_round_ms": request["tpot_ms"] * (request["output"] - 1) / rounds
            if request["tpot_ms"] is not None else None}


def paired_summary(rows):
    groups = defaultdict(dict)
    for row in rows:
        if row["pass"]:
            key = (row["experiment_id"], row["profile"], row["targets"][0], row["output_budgets"][0], row["backend"])
            groups[key][(row["seed"], row["input_token_sha256"])] = row["requests"][0] | speculative_observation(row)
    metrics = ("ttft_s", "tpot_ms", "decode_tokens_s", "elapsed_s", "sse_gap_p95_ms", "verify_rounds",
               "draft_acceptance", "mean_advance", "estimated_round_ms")
    for (experiment, profile, target, budget, backend), samples in sorted(groups.items()):
        other = "sglang" if backend == "vllm" else "vllm"
        variant = profile.split("-")[-1] in {"custom", "nccl", "eager", "triton", "flashinfer", "marked"}
        reference = (experiment, profile.rsplit("-", 1)[0], target, budget, backend) if variant else (
            experiment, profile, target, budget, other)
        paired = samples.keys() & groups.get(reference, {}).keys()
        single = experiment == "ablation-results" and not variant
        selected = samples.keys() if single else paired
        row = {"experiment_id": experiment, "backend": backend, "profile": profile, "input": target, "output": budget,
               "valid_n": len(samples), "paired_n": len(paired),
               "summary_n": len(selected), "summary_scope": "valid" if single else "paired",
               "paired_backend": reference[-1], "paired_profile": reference[1],
               "paired_seeds": " ".join(str(seed) for seed, _ in sorted(paired))}
        for metric in metrics:
            values = [samples[key][metric] for key in selected if samples[key].get(metric) is not None]
            row.update({f"{metric}_median": median(values) if values else None,
                        f"{metric}_min": min(values) if values else None,
                        f"{metric}_max": max(values) if values else None})
        yield row


def read_telemetry(path):
    result = defaultdict(list)
    if not path.is_file():
        return result
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream, skipinitialspace=True)
        for row in rows:
            date, gpu, temperature, power, sm, mem, cap, thermal, util, _ = row.values()
            result[int(gpu)].append((datetime.strptime(date, "%Y/%m/%d %H:%M:%S.%f"),
                                    int(temperature), float(power), int(sm), int(mem),
                                    cap == "Active", thermal == "Active", int(util)))
    return result


def sample_telemetry(row, readings):
    begin = datetime.fromisoformat(row["started_at"]).replace(tzinfo=None)
    end = begin + timedelta(seconds=row["elapsed_s"])
    data = {}
    for gpu in row["gpus"]:
        samples = [point[1:] for point in readings[gpu] if begin <= point[0] <= end]
        if not samples:
            continue
        temperature, power, sm, memory, cap, thermal, util = zip(*samples)
        data[gpu] = {"samples": len(samples), "temperature_max_c": max(temperature),
                     "power_median_w": median(power), "power_max_w": max(power),
                     "sm_clock_median_mhz": median(sm), "memory_clock_median_mhz": median(memory),
                     "power_cap_samples": sum(cap), "thermal_limit_samples": sum(thermal),
                     "utilization_median_pct": median(util)}
    return data


def export_benchmarks(run_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    matrix = load_matrix()
    env_path = run_dir / "environment.json"
    env = json.loads(env_path.read_text()) if env_path.is_file() else {"run_id": run_dir.name, "engine": {}}
    versions = env["engine"]
    pure = matrix["profiling"]["pure-scaling"]
    readings = read_telemetry(run_dir / "gpu-telemetry.csv")
    launches = {(row["backend"], row["profile"]): row for row in read_rows(run_dir / "launches.jsonl")}
    files = {"decode-benchmark": [], "mtp-benchmark": [], "ablation-results": []}
    for filename in ("performance.jsonl", "ablations.jsonl"):
        for row in read_rows(run_dir / filename):
            backend = row["backend"]
            if backend not in versions:
                executable = sys.executable if backend == "vllm" else matrix["sglang-python"]
                release = subprocess.check_output([
                    executable, "-c", "import importlib.metadata as m, sys; print(m.version(sys.argv[1]))", backend,
                ], text=True).strip()
                versions[backend] = {"dependencies": {backend: release}, "source_commit": None}
            version = versions[backend]
            if filename == "ablations.jsonl":
                experiment = "ablation-results"
            elif row["draft"] == 0 and row["output_budgets"] == [pure["output"]]:
                experiment = "decode-benchmark"
            else:
                experiment = "mtp-benchmark"
            launch = launches[(row["backend"], row["profile"])]
            engine = launch["engine"]
            planned = {"graph": engine.get("compilation-config", {}).get("cudagraph_mode"),
                       "eager": engine["enforce-eager"], "max_model_len": engine["max-model-len"],
                       "custom_all_reduce_disabled": engine.get("disable-custom-all-reduce", False),
                       "attention": (launch["sglang"] or {}).get("attention", engine.get("attention-backend", "auto")),
                       "prefill_batch_tokens": engine["max-num-batched-tokens"]}
            if backend == "sglang":
                planned["native_decode_graph"] = "disabled" if planned["eager"] else "full"
            files[experiment].append(dict(row, run_id=env["run_id"], experiment_id=experiment,
                                          engine_version=version["dependencies"][row["backend"]],
                                          source_commit=version["source_commit"],
                                          requested_config=planned,
                                          gpu_telemetry=sample_telemetry(row, readings)))
    for name, rows in files.items():
        if rows:
            (output / f"{name}.jsonl").write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
    table = list(paired_summary([row for rows in files.values() for row in rows]))
    if table:
        with (output / "benchmark-summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)


def measure(cfg, tokenizer, output, backend, profile, target, budget, repeats, seeds, warmup):
    passed = valid_seeds(read_rows(output), backend, profile, target, budget)
    if len(passed) >= repeats and set(seeds[:repeats]).issubset(passed):
        return
    initial = prepare_case(tokenizer, target, budget, seeds[0] - 1)
    probe = request(cfg, initial.case, fill_output=True, output_tokens=warmup,
                    prompt_token_ids=initial.token_ids, sampling_seed=seeds[0] - 1)
    if probe["status"] != 200 or not probe["done"] or probe["input"] != target or probe["output"] != warmup:
        raise RuntimeError(f"预热请求失败，HTTP {probe['status']} · {probe['error']}")
    for index, seed in enumerate(seeds):
        if index >= repeats and len(passed) >= repeats:
            break
        if seed in passed:
            continue
        item = prepare_case(tokenizer, target, budget, seed)
        gpus = cfg["service"]["gpus"]
        started = datetime.now().astimezone().isoformat(timespec="milliseconds")
        clocks = gpu_clock_snapshot(gpus)
        result = run_group(cfg, [item.case], fill_output=True, budgets=[budget],
                           prompt_token_ids=[item.token_ids], sampling_seed=seed)
        sample = result["requests"][0]
        success = valid(sample, target, budget)
        row = dict(result, backend=backend, profile=profile, tp=len(gpus), gpus=gpus,
                   draft=cfg["engine"].get("speculative-config", {}).get("num_speculative_tokens", 0),
                   cache="cold", targets=[target], output_budgets=[budget], seed=seed,
                   input_token_sha256=item.input_sha256, started_at=started,
                   gpu_clock_pre=clocks, gpu_clock_post=gpu_clock_snapshot(gpus), **{"pass": success})
        append(output, row)
        if success:
            passed.add(seed)
        print(f"{datetime.now():%H:%M:%S} {backend} {profile} {target}+{budget} seed={seed} "
              f"TPOT={sample['tpot_ms']} ms · {'通过' if success else '失败'}", flush=True)


def workloads(profile, matrix, phase):
    if (phase in {"core", "scaling"} and "-" not in profile) or phase == "bridge":
        case = matrix["pure-scaling"]
        yield case["input"], case["output"]
    if phase in {"core", "speculative"} and profile not in {"tp1"}:
        spec = matrix["speculative"]
        yield from ((length, spec["output"]) for length in spec["inputs"])
    if phase == "ablations":
        case = matrix["ablations"]
        yield from ((length, case["output"]) for length in case["inputs"])


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("vllm", "sglang"), action="append")
    parser.add_argument("--profile", action="append")
    parser.add_argument("--phase", choices=("core", "scaling", "speculative", "bridge", "ablations"), default="core")
    parser.add_argument("--input-tokens", type=int, action="append")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--seed", type=int, action="append", help="使用指定配对种子，默认取 YAML 中的种子")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--export", type=Path, help="仅导出脱敏基准记录和配对汇总")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    if args.export:
        export_benchmarks(args.run_dir, args.export)
        return
    matrix = load_matrix()["profiling"]
    profiles = args.profile or ("tp1", "tp2", "tp4", "tp2-mtp3", "tp4-mtp3")
    repeats = args.repeats or matrix["repeats"]
    seeds = args.seed or matrix["seeds"]
    if not 1 <= repeats <= len(set(seeds)):
        parser.error("重复次数需小于或等于可用的配对种子数")
    jobs = [(backend, profile, [(target, budget) for target, budget in workloads(profile, matrix, args.phase)
                                if args.input_tokens is None or target in args.input_tokens])
            for profile in profiles for backend in args.backend or ("vllm", "sglang")]
    jobs = [(backend, profile, cases) for backend, profile, cases in jobs if cases]
    if args.dry_run:
        for job in jobs:
            print(*job)
        return
    if args.run_dir.is_relative_to(ROOT) or args.run_dir.stat().st_mode & 0o077:
        parser.error("实验目录需在仓库之外并保持用户私有")
    output = args.run_dir / ("ablations.jsonl" if args.phase == "ablations" else "performance.jsonl")
    with locked(args.run_dir / "matrix.lock"):
        tokenizer = None
        for backend, profile, cases in jobs:
            rows = read_rows(output)
            cases = [(target, budget) for target, budget in cases if not set(seeds[:repeats]).issubset(
                valid_seeds(rows, backend, profile, target, budget))]
            if not cases:
                continue
            cfg = profiling_config(args.run_dir, backend, profile)
            service = Service(cfg)
            require_free(cfg["service"]["gpus"])
            print(f"{datetime.now():%H:%M:%S} 开始 {backend} {profile}", flush=True)
            try:
                with direct(cfg, load_matrix()["startup-timeout"]) as active:
                    if tokenizer is None:
                        tokenizer = load_tokenizer(active)
                    saved = service.last_run()
                    append(args.run_dir / "launches.jsonl", {
                        "backend": backend, "profile": profile, "engine": active["engine"],
                        "sglang": active.get("sglang"), "service_snapshot": str(service.snapshot),
                        "log": saved.get("log"),
                    })
                    for target, budget in cases:
                        measure(active, tokenizer, output, backend, profile, target, budget,
                                repeats, seeds, matrix["warmup-tokens"])
            except (httpx.HTTPError, OSError, RuntimeError, ValueError) as exc:
                append(args.run_dir / "failures.jsonl", {"backend": backend, "profile": profile,
                       "error": type(exc).__name__, "detail": str(exc), "phase": args.phase})
                print(f"{backend} {profile} · {exc}", flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
