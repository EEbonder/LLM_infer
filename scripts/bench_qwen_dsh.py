"""在私有临时工作区驱动安装版 DSH 的真实工具和多轮会话。"""

import asyncio
import json
import os
from pathlib import Path
import shutil
import signal
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import yaml

from dsh_qwen_config import REMOTE_KEY_ENV, REMOTE_PRESET, render_remote_connection
from qwen_service import ROOT, load_config


def fixture(workspace: Path, user: int):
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


def configure_dsh(run: Path, executable: str, url: str, compact: bool, engine):
    # DSH 会更新 profile 的入口文件。只读复用已安装依赖，其他状态放在临时目录。
    source = Path(os.getenv("DSH_HOME") or Path.home() / ".dsh") / "profiles" / "dsh-tui"
    target = run / "home/profiles/dsh-tui"
    target.mkdir(parents=True)
    for name in ("package.json", "cordis.patch.yml"):
        shutil.copyfile(source / name, target / name)
    (target / "node_modules").symlink_to((source / "node_modules").resolve(), target_is_directory=True)
    if (source.parent / "node_modules").is_dir():
        (target.parent / "node_modules").symlink_to((source.parent / "node_modules").resolve(), target_is_directory=True)

    cfg = {"engine": engine, "dsh": load_config()["dsh"]}
    patch = yaml.safe_load(render_remote_connection(cfg, run, url, executable))
    route = next(row["config"] for row in patch if row["id"] == "agent-default-model")
    patch.extend([
        {"id": "dsh-tui", "disabled": True},
        {"id": "llm-deepseek", "config": {"apiKeyEnv": "QWEN_BENCH_NO_CLOUD", "baseURL": "http://127.0.0.1:1/v1"}},
        {"insert": [
            {"id": "qwen-dsh-workload", "name": (ROOT / "tests/fixtures/dsh_workload.mjs").as_uri(),
             "config": {"compact": compact, "route": route, "preset": REMOTE_PRESET}},
        ]},
    ])
    path = run / "patch.yml"
    path.write_text(yaml.safe_dump(patch, sort_keys=False, allow_unicode=True))
    return path


async def dsh_work(url, key, user, spec, rows, workflows, *, engine):
    executable = shutil.which("dsh")
    if not executable:
        workflows.append({"user": user, "source": "dsh-sdk", "complete": False, "error": "dsh_not_installed",
                          "elapsed_s": 0})
        return
    with TemporaryDirectory(prefix="qwen-dsh-bench-") as temporary:
        run = Path(temporary)
        workspace = run / "workspace"
        workspace.mkdir()
        fixture(workspace, user)
        patch = configure_dsh(run, executable, url, spec.get("compact", False), engine)
        result_path = run / "result.jsonl"
        env = os.environ | {
            "DSH_HOME": str(run / "home"), "DSH_TUI_SESSION_ROOT": str(run / "sessions"),
            "DSH_TELEMETRY_DISABLED": "1", "DSH_PERMISSION_MODE": "workspace-write",
            REMOTE_KEY_ENV: key, "QWEN_BENCH_NO_CLOUD": "test-fixture",
            "DEEPSEEK_API_KEY": "test-fixture", "DEEPSEEK_BASE_URL": "http://127.0.0.1:1/v1",
            "QWEN_BENCH_RESULT": str(result_path), "QWEN_BENCH_DSH": str(Path(executable).resolve()),
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
            "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
        }
        begin = perf_counter()
        with (run / "dsh.log").open("w") as log:
            process = await asyncio.create_subprocess_exec(
                executable, "--profile", "dsh-tui", "--patch", str(patch),
                cwd=workspace, env=env, start_new_session=True,
                stdout=log, stderr=log, stdin=asyncio.subprocess.DEVNULL,
            )
            try:
                await process.wait()
            except asyncio.CancelledError:
                if process.returncode is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        await asyncio.wait_for(process.wait(), 5)
                    except TimeoutError:
                        os.killpg(process.pid, signal.SIGKILL)
                        await process.wait()
                    except ProcessLookupError:
                        pass
                workflows.append({"user": user, "source": "dsh-sdk", "complete": False,
                                  "error": "cancelled", "elapsed_s": perf_counter() - begin})
                raise
        fields = [json.loads(line) for line in result_path.read_text().splitlines()] if result_path.exists() else []
        for row in fields:
            if row["kind"] == "request":
                rows.append(row | {"user": user, "source": "dsh-sdk"})
        final = next((row for row in fields if row["kind"] == "workflow"), {})
        workflows.append({
            **final, "user": user, "source": "dsh-sdk", "elapsed_s": round(perf_counter() - begin, 4),
            "complete": bool(final.get("complete") and process.returncode == 0),
            "exit_code": process.returncode, **({"error": "dsh_process_failed"} if not final else {}),
        })
