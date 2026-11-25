"""在私有临时工作区驱动安装版 DSH 的真实工具和多轮会话。"""

import argparse
import asyncio
from contextlib import suppress
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import yaml

from dsh_qwen import render_patch
from dsh_qwen_config import PRESET, REMOTE_KEY_ENV, REMOTE_PRESET, render_remote_connection
from qwen_service import CONFIG, ROOT, Service, api_key, base_url, check_api, gpu_info, load_config, model_name


def fixture(workspace: Path, user: int, *, long_session: bool = False):
    price = 180 + 10 * user
    (workspace / "project.py").write_text(
        "from billing import total_cents\n\n"
        "def charge(quantity, unit_cents, discount_percent):\n"
        "    return total_cents(quantity, unit_cents, discount_percent)\n",
    )
    (workspace / "billing.py").write_text(
        "def total_cents(quantity: int, unit_cents: int, discount_percent: int) -> int:\n"
        '    """Apply a percent discount to the complete line subtotal."""\n'
        "    subtotal = quantity * unit_cents\n"
        "    return subtotal - (unit_cents * discount_percent // 100)\n",
    )
    (workspace / "test_billing.py").write_text(
        "import unittest\nfrom project import charge\n\n"
        "class BillingTests(unittest.TestCase):\n"
        "    def test_three_units(self):\n"
        f"        self.assertEqual(charge(3, {price}, 25), {price * 3 - price * 3 * 25 // 100})\n\n"
        "    def test_reject_over_100(self):\n"
        "        with self.assertRaises(ValueError):\n"
        f"            charge(3, {price}, 101)\n",
    )
    if long_session:
        # 最终验收用例在续轮才放入工作区，避免提前暴露后续需求。
        (workspace.parent / "acceptance.py").write_text(
            "import unittest\nfrom project import charge, charge_invoice\n\n"
            "class AcceptanceTests(unittest.TestCase):\n"
            "    def test_keeps_per_line_rounding(self):\n"
            "        self.assertEqual(charge_invoice([(1, 101, 50), (1, 101, 50)]), 102)\n\n"
            "    def test_zero_quantity(self):\n"
            "        self.assertEqual(charge(0, 101, 100), 0)\n"
            "        self.assertEqual(charge_invoice([]), 0)\n\n"
            "    def test_rejects_negative_quantity(self):\n"
            "        with self.assertRaises(ValueError):\n"
            "            charge(-1, 101, 25)\n"
            "        with self.assertRaises(ValueError):\n"
            "            charge_invoice([(1, 101, 50), (-1, 101, 25)])\n"
        )


def summarize_turns(turns: list[dict], requests: list[dict]) -> list[dict]:
    result = []
    for turn in turns:
        calls = [row for row in requests if row.get("turn") == turn["turn"]]
        used = [row for row in calls if row["usage_reported"] and row["output"] is not None]
        result.append(turn | {
            "model_requests": len(calls), "usage_samples": len(used),
            "output_tokens": sum(row["output"] for row in used) if used else None,
            "peak_input_tokens": max((row["input"] for row in used if row["input"] is not None), default=None),
            "cached_input_tokens": sum(row["cached"] for row in used) if used else None,
        })
    return result


def configure_dsh(run: Path, executable: str, url: str, spec, cfg: dict, direct: bool):
    # DSH 会更新 profile 的入口文件。只读复用已安装依赖，其他状态放在临时目录。
    source = Path(os.getenv("DSH_HOME") or Path.home() / ".dsh") / "profiles" / "dsh-tui"
    target = run / "home/profiles/dsh-tui"
    target.mkdir(parents=True)
    for name in ("package.json", "cordis.patch.yml"):
        shutil.copyfile(source / name, target / name)
    (target / "node_modules").symlink_to((source / "node_modules").resolve(), target_is_directory=True)
    if (source.parent / "node_modules").is_dir():
        (target.parent / "node_modules").symlink_to((source.parent / "node_modules").resolve(), target_is_directory=True)

    dsh, engine = cfg["dsh"], cfg["engine"]
    default_children = dsh["max-active-subagents"] if direct else dsh.get("remote-max-active-subagents", 2)
    children = spec.get("children", min(2, default_children))
    if not 1 <= children <= dsh["max-active-subagents"]:
        raise ValueError("基准子 Agent 数须在本地工作配置的上限以内")
    if direct:
        patch = yaml.safe_load(render_patch(cfg | {"dsh": dsh | {"max-active-subagents": children}}, run))
    else:
        if "children" in spec:
            dsh = dsh | {"remote-max-active-subagents": children}
        patch = yaml.safe_load(render_remote_connection({"engine": engine, "dsh": dsh}, run, url, executable))
    route = next(row["config"] for row in patch if row["id"] == "agent-default-model")
    patch.extend([
        {"id": "dsh-tui", "disabled": True},
        {"id": "llm-deepseek", "config": {"apiKeyEnv": "QWEN_BENCH_NO_CLOUD", "baseURL": "http://127.0.0.1:1/v1"}},
        {"insert": [
            {"id": "qwen-dsh-workload", "name": (ROOT / "tests/fixtures/dsh_workload.mjs").as_uri(),
             "config": {"compact": spec.get("compact", False), "children": children,
                        "longSession": spec.get("long_session", False),
                        "forkHistory": spec.get("fork_history", 0), "route": route,
                        "contextWindow": engine["max-model-len"],
                        "compactionRatio": dsh["compaction"],
                        "forkTimeoutMs": 1000 * dsh.get("stream-idle-timeout-s", 180),
                        "preset": PRESET if direct else REMOTE_PRESET}},
        ]},
    ])
    path = run / "patch.yml"
    path.write_text(yaml.safe_dump(patch, sort_keys=False, allow_unicode=True))
    return path


async def dsh_work(url, key, user, spec, rows, workflows, *, cfg: dict, direct: bool = False):
    executable = shutil.which(str(Path(cfg["dsh"]["executable"]).expanduser()) if direct else "dsh")
    if not executable:
        workflows.append({"user": user, "source": "dsh-sdk", "complete": False, "error": "dsh_not_installed",
                          "elapsed_s": 0})
        return
    with TemporaryDirectory(prefix="qwen-dsh-bench-") as temporary:
        run = Path(temporary)
        workspace = run / "workspace"
        workspace.mkdir()
        fixture(workspace, user, long_session=spec.get("long_session", False))
        patch = configure_dsh(run, executable, url, spec, cfg, direct)
        result_path = run / "result.jsonl"
        env = os.environ | {
            "DSH_HOME": str(run / "home"), "DSH_TUI_SESSION_ROOT": str(run / "sessions"),
            "DSH_TELEMETRY_DISABLED": "1", "DSH_PERMISSION_MODE": "workspace-write",
            ("QWEN_LOCAL_API_KEY" if direct else REMOTE_KEY_ENV): key,
            "QWEN_BENCH_NO_CLOUD": "test-fixture",
            "DEEPSEEK_API_KEY": "test-fixture", "DEEPSEEK_BASE_URL": "http://127.0.0.1:1/v1",
            "QWEN_BENCH_RESULT": str(result_path), "QWEN_BENCH_DSH": str(Path(executable).resolve()),
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
            "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
        }
        begin = perf_counter()
        cancelled = False
        with (run / "dsh.log").open("w") as log:
            process = await asyncio.create_subprocess_exec(
                executable, "--profile", "dsh-tui", "--patch", str(patch),
                cwd=workspace, env=env, start_new_session=True,
                stdout=log, stderr=log, stdin=asyncio.subprocess.DEVNULL,
            )
            try:
                await process.wait()
            except asyncio.CancelledError:
                cancelled = True
                if process.returncode is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        await asyncio.wait_for(process.wait(), 5)
                    except TimeoutError:
                        os.killpg(process.pid, signal.SIGKILL)
                        await process.wait()
                    except ProcessLookupError:
                        pass
                raise
            finally:
                records = result_path.read_text().splitlines(keepends=True) if result_path.exists() else []
                fields = [json.loads(line) for line in records if line.endswith("\n")]
                requests = [row for row in fields if row["kind"] == "request"]
                rows.extend(row | {"user": user, "source": "dsh-sdk"} for row in requests)
                final = next((row for row in fields if row["kind"] == "workflow"), {})
                turns = summarize_turns([row for row in fields if row["kind"] == "turn"], requests)
                workflows.append({
                    **final, "user": user, "source": "dsh-sdk", "elapsed_s": round(perf_counter() - begin, 4),
                    "complete": bool(final.get("complete") and process.returncode == 0),
                    "exit_code": process.returncode,
                    **({"turns": turns} if turns else {}),
                    **({"error": "cancelled" if cancelled else "dsh_process_failed"} if not final else {}),
                })


async def sample_gpu_peak(gpus: list[int], peak: dict[int, int]):
    while True:
        readings = await asyncio.to_thread(gpu_info)
        for gpu in gpus:
            peak[gpu] = max(peak.get(gpu, 0), int(readings[gpu][1]))
        await asyncio.sleep(1)


async def run_direct(args):
    from bench_qwen_api import read_metrics, summarize_engine
    from bench_qwen_workload import samples
    from qwen_service import api_client

    cfg = Service(load_config(args.config, args.overlay)).active_config()
    check_api(cfg)
    if not 0 <= args.fork_history < cfg["engine"]["max-model-len"] * cfg["dsh"]["compaction"] - 8192:
        raise ValueError("Fork 合成历史须给工具、对话和输出保留空间，并低于压缩阈值")
    spec = {"children": args.children, "fork_history": args.fork_history, "compact": args.compact,
            "long_session": args.long_session}
    rows, workflows = [], []
    peak = {}
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    with api_client(cfg, timeout=5) as client:
        before, old_buckets = read_metrics(client)
        sampler = asyncio.create_task(sample_gpu_peak(cfg["service"]["gpus"], peak))
        try:
            await asyncio.wait_for(
                dsh_work(base_url(cfg) + "/v1", api_key(cfg), 0, spec, rows, workflows,
                         cfg=cfg, direct=True),
                timeout=args.timeout,
            )
        except TimeoutError:
            if workflows:
                workflows[0]["error"] = "scenario_deadline"
            else:
                workflows.append({"complete": False, "error": "scenario_deadline"})
        finally:
            sampler.cancel()
            with suppress(asyncio.CancelledError):
                await sampler
        after, new_buckets = read_metrics(client)
    for row in rows:
        row["chunk_gap_ms"] = samples(row.pop("_gaps"))
    delta = {name: after[name] - before.get(name, 0)
             for name in after if name.endswith(("_total", "_sum", "_count"))}
    data = {
        "label": args.label, "started_at": started, "gpus": cfg["service"]["gpus"],
        "model": model_name(cfg), "max_model_len": cfg["engine"]["max-model-len"], "gpu_peak_MiB": peak,
        "tp": cfg["engine"]["tensor-parallel-size"], **spec, "requests": rows, "workflows": workflows,
        "metrics_delta": delta, "engine_histograms": summarize_engine(delta, old_buckets, new_buckets),
    }
    with args.output.open("a") as out:
        print(json.dumps(data, ensure_ascii=False), file=out)
    print(args.label, workflows, flush=True)
    return int(not workflows[0]["complete"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--children", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--fork-history", type=int, default=0,
                        help="Fork 前添加的合成历史大小，实际输入以服务端为准")
    scenario = parser.add_mutually_exclusive_group()
    scenario.add_argument("--compact", action="store_true")
    scenario.add_argument("--long-session", action="store_true", help="在同一会话中运行六轮开发及压缩续接")
    parser.add_argument("--timeout", type=float, default=360)
    parser.add_argument("--label")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.long_session and args.fork_history:
        parser.error("六轮开发使用同一会话追加历史")
    return asyncio.run(run_direct(args))


if __name__ == "__main__":
    sys.exit(main())
