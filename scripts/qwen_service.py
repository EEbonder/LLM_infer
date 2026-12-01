"""推理 API 的配置、tmux 启停和本地客户端共用入口。"""

import argparse
import csv
import fcntl
import json
import os
import secrets
import shlex
import socket
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep, strftime

import httpx
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/vllm.yaml"
TURBO_OVERLAY = ROOT / "configs/vllm-turbo.yaml"
LONG_OVERLAY = ROOT / "configs/vllm-long.yaml"
DEEPSEEK_CONFIG = ROOT / "configs/vllm-deepseek.yaml"
DEEPSEEK_TURBO_OVERLAY = ROOT / "configs/vllm-deepseek-turbo.yaml"
TMUX = ["tmux", "-L", "llm-infer", "-f", "/dev/null"]


def load_config(path=CONFIG, overlay=None, mode=None):
    cfg = yaml.safe_load(Path(path).read_text())
    deepseek = Path(path).resolve() == DEEPSEEK_CONFIG
    if deepseek and overlay == LONG_OVERLAY:
        raise ValueError("--long 选择 Qwen 百万上下文实例，与 --deepseek 分开使用")
    turbo = DEEPSEEK_TURBO_OVERLAY if deepseek else TURBO_OVERLAY
    for supplement in (turbo if mode == "turbo" else None, overlay):
        if not supplement:
            continue
        # 实验覆盖文件按节替换参数，保留稳定服务的基础配置。
        for section, values in yaml.safe_load(Path(supplement).read_text()).items():
            cfg.setdefault(section, {}).update(values)
    if mode == "eager":
        cfg["engine"]["enforce-eager"] = True
        cfg["engine"].pop("compilation-config", None)
    elif mode in ("graph", "turbo"):
        cfg["engine"]["enforce-eager"] = False
        if not deepseek:
            cfg["engine"]["compilation-config"] = yaml.safe_load(CONFIG.read_text())["engine"]["compilation-config"]
    return cfg


def add_service_config_arguments(parser):
    configs = parser.add_mutually_exclusive_group()
    configs.add_argument("--config", default=CONFIG, type=Path, help="指定主配置")
    configs.add_argument("--deepseek", action="store_const", const=DEEPSEEK_CONFIG, dest="config",
                         help="选择独立的 DeepSeek V4.1 Flash 实例")
    overlays = parser.add_mutually_exclusive_group()
    overlays.add_argument("--overlay", type=Path, help="叠加实验配置")
    overlays.add_argument("--long", action="store_const", const=LONG_OVERLAY, dest="overlay",
                          help="选择独立的 Qwen 百万上下文实例")


def inference_mode(engine, profile=None):
    if engine.get("enforce-eager"):
        mode = "Eager"
    else:
        compilation = engine.get("compilation-config")
        graph = compilation.get("cudagraph_mode") if isinstance(compilation, dict) else None
        if graph == "NONE":
            mode = "CUDA Graph 关闭"
        else:
            mode = f"CUDA Graph ({graph})" if graph else "自动"
    return f"{profile} · {mode}" if profile else mode


def base_url(cfg):
    engine = cfg["engine"]
    host = cfg["service"].get("connect-host", engine["host"])
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    address = f"[{host}]" if ":" in host else host
    return f"http://{address}:{engine['port']}"


def api_key(cfg, create=False):
    path = Path(cfg["service"]["key-file"]).expanduser()
    if create:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            with path.open("x") as new_key:
                new_key.write(secrets.token_urlsafe(32) + "\n")
        except FileExistsError:
            pass
    if path.stat().st_mode & 0o077:
        raise ValueError(f"密钥文件须为用户私有，请设置 chmod 600 {path}")
    key = path.read_text().strip()
    if not key:
        raise ValueError(f"密钥文件为空 {path}")
    return key


def api_client(cfg, timeout=900):
    return httpx.Client(
        base_url=base_url(cfg),
        headers={"Authorization": f"Bearer {api_key(cfg)}"},
        timeout=timeout,
        trust_env=False,
    )


def model_name(cfg):
    return cfg["engine"]["served-model-name"][0]


def engine_executable(cfg):
    configured = cfg["service"].get("engine-executable")
    if configured:
        return (ROOT / Path(configured).expanduser()).resolve()
    return Path(sys.executable).with_name("vllm")


def check_api(cfg):
    with api_client(cfg, timeout=3) as client:
        client.get("/health").raise_for_status()
        response = client.get("/v1/models")
        response.raise_for_status()
    model = next((m for m in response.json()["data"] if m["id"] == model_name(cfg)), None)
    if not model or model.get("max_model_len") != cfg["engine"]["max-model-len"]:
        raise ValueError("运行中的模型 ID 或最大上下文与配置不一致")
    return model


def gpu_info():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"],
        text=True,
    )
    return {int(row[0]): [value.strip() for value in row[1:]]
            for row in csv.reader(result.splitlines())}


def compute_processes():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
         "--format=csv,noheader,nounits"],
        text=True,
    )
    return [(uuid.strip(), int(pid), memory.strip())
            for uuid, pid, memory in csv.reader(result.splitlines())]


def process_tree(root):
    children = {}
    for line in subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True).splitlines():
        pid, parent = map(int, line.split())
        children.setdefault(parent, []).append(pid)
    tree = {root}
    todo = [root]
    while todo:
        branch = children.get(todo.pop(), [])
        tree.update(branch)
        todo.extend(branch)
    return tree


class Service:
    def __init__(self, cfg):
        self.cfg = cfg
        self.name = cfg["service"]["name"]
        self.directory = Path(cfg["service"]["state-dir"]).expanduser() / self.name
        self.snapshot = self.directory / "run.json"
        self.target = f"={self.name}"

    def running(self):
        return subprocess.run(
            TMUX + ["has-session", "-t", self.target], capture_output=True
        ).returncode == 0

    def last_run(self):
        return json.loads(self.snapshot.read_text())

    def save_run(self, run):
        pending = self.snapshot.with_suffix(".tmp")
        pending.write_text(json.dumps(run, ensure_ascii=False, indent=2))
        pending.replace(self.snapshot)

    def active_config(self):
        return self.last_run()["config"] if self.running() else self.cfg

    def check_other_services(self, selected, port):
        for snapshot in self.directory.parent.glob("*/run.json"):
            if snapshot == self.snapshot:
                continue
            running = subprocess.run(
                TMUX + ["has-session", "-t", f"={snapshot.parent.name}"], capture_output=True
            ).returncode == 0
            if running:
                other = json.loads(snapshot.read_text())
                if set(selected).intersection(other["gpus"]) or port == other["config"]["engine"]["port"]:
                    raise ValueError(f"{snapshot.parent.name} 正在使用所选 GPU 或端口")

    def start(self):
        if self.running():
            raise ValueError(f"{self.name} 已启动。请查看 status，待任务结束后先执行 stop")
        service, engine = self.cfg["service"], self.cfg["engine"]
        model = (ROOT / service["model"]).resolve()
        if not (model / "config.json").is_file():
            raise ValueError(f"找不到模型配置 {model}")
        executable = engine_executable(self.cfg)
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise ValueError(f"找不到推理引擎入口 {executable}")
        indices = service["gpus"]
        devices = gpu_info()
        if len(set(indices)) != len(indices) or len(indices) != engine["tensor-parallel-size"]:
            raise ValueError("GPU 列表须无重复，且张数须与 TP 一致")
        selected = [devices[index][0] for index in indices]
        self.check_other_services(selected, engine["port"])
        busy = [pid for uuid, pid, _ in compute_processes() if uuid in selected]
        if busy:
            raise ValueError(f"GPU {indices} 已有计算进程 {busy}")
        if ram_limit := service.get("min-available-ram-gib"):
            memory = Path("/proc/meminfo").read_text().splitlines()
            available_kib = int(next(line for line in memory if line.startswith("MemAvailable:")).split()[1])
            if available_kib < ram_limit * 1024**2:
                raise ValueError(f"可用主机内存为 {available_kib / 1024**2:.1f} GiB，此配置需要 {ram_limit} GiB")
        family, kind, proto, _, address = socket.getaddrinfo(
            engine["host"], engine["port"], type=socket.SOCK_STREAM
        )[0]
        with socket.socket(family, kind, proto) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(address)
        api_key(self.cfg, create=True)
        stamp = strftime("%Y%m%d-%H%M%S")
        log = self.directory / f"serve-{stamp}-{os.getpid()}.log"
        native = self.directory / "engine.yaml"
        # vLLM 的 --middleware 是追加型参数，按项通过命令行传入。
        native.write_text(yaml.safe_dump({k: v for k, v in engine.items() if k != "middleware"}, sort_keys=False))
        run = {"config": self.cfg, "model": str(model), "gpus": selected,
               "native": str(native), "log": str(log), "stopped": False}
        self.save_run(run)
        cmd = shlex.join([sys.executable, "-B", __file__, "_run", str(self.snapshot)])
        subprocess.run(TMUX + ["new-session", "-d", "-s", self.name, "exec " + cmd], check=True)
        print(f"已启动 {self.name} · GPU {indices} · TP {len(indices)} · "
              f"{inference_mode(engine, service.get('profile'))} · {base_url(self.cfg)}/v1")
        print(f"日志 {log}")

    def gpu(self):
        indices = self.active_config()["service"]["gpus"]
        devices = gpu_info()
        processes = compute_processes()
        for index in indices:
            uuid, used, total, util = devices[index]
            print(f"GPU {index}  {used}/{total} MiB  利用率 {util}%")
            for process_uuid, pid, memory in processes:
                if uuid == process_uuid:
                    print(f"  PID {pid}  {memory} MiB")

    def stop(self):
        if not self.running():
            print(f"{self.name} 已停止")
            return
        run = self.last_run()
        pane_id, pane_pid = subprocess.check_output(
            TMUX + ["list-panes", "-t", self.target, "-F", "#{pane_id} #{pane_pid}"], text=True
        ).split()
        workers = {pid for _, pid, _ in compute_processes()} & process_tree(int(pane_pid))
        subprocess.run(TMUX + ["send-keys", "-t", pane_id, "C-c"], check=True)
        deadline = monotonic() + 60
        while monotonic() < deadline:
            if not self.running():
                remaining = workers & {pid for _, pid, _ in compute_processes()}
                if not remaining:
                    run["stopped"] = True
                    self.save_run(run)
                    print(f"{self.name} 已停止，推理进程已释放 GPU")
                    return
            sleep(0.5)
        raise ValueError("服务尚未退出，请查看 status、gpu 和日志")

    def status(self):
        if not self.running():
            if self.snapshot.exists():
                run = self.last_run()
                print(f"{self.name} {'已停止' if run.get('stopped') else '上次启动已退出，请检查日志'}")
                print(f"上次运行日志 {run['log']}")
            else:
                print(f"{self.name} 尚未启动")
            return
        cfg = self.last_run()["config"]
        engine, service = cfg["engine"], cfg["service"]
        mode = inference_mode(engine, service.get("profile"))
        generation = engine.get("override-generation-config")
        output = generation.get("max_new_tokens") if isinstance(generation, dict) else None
        limits = f" · 输出上限 {output} tokens" if output is not None else ""
        devices = f"GPU {service['gpus']} · TP {engine['tensor-parallel-size']}"
        try:
            model = check_api(cfg)
            print(f"就绪 · {model['id']} · {model['max_model_len']} tokens{limits} · {mode} · {devices}")
        except (ValueError, OSError, httpx.HTTPError) as exc:
            print(f"启动中 · {mode} · {devices} · API 尚未就绪 · {exc}")
        self.gpu()

    def logs(self, follow):
        log = self.last_run()["log"]
        os.execvp("tail", ["tail", "-n", "120"] + (["-F"] if follow else []) + [log])


def run_engine(snapshot):
    run = json.loads(Path(snapshot).read_text())
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": ",".join(run["gpus"]),
        "VLLM_API_KEY": api_key(run["config"]),
        "HF_HUB_OFFLINE": "1",
    } | run["config"].get("engine-env", {})
    middleware = run["config"]["engine"].get("middleware") or ()
    if isinstance(middleware, str):
        middleware = (middleware,)
    if middleware:
        paths = env.get("PYTHONPATH", "").split(os.pathsep)
        scripts_dir = str(ROOT / "scripts")
        if scripts_dir not in paths:
            env["PYTHONPATH"] = os.pathsep.join([scripts_dir, *filter(None, paths)])
    with open(run["log"], "a") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    executable = engine_executable(run["config"])
    if run["config"]["service"].get("engine-executable"):
        env["PATH"] = os.pathsep.join(filter(None, (str(executable.parent), env.get("PATH"))))
    if run["config"]["service"].get("backend") == "sglang":
        launcher = ROOT / "scripts/bench_qwen_engines.py"
        os.execve(executable, [str(executable), "-B", str(launcher), "_sglang", snapshot], env)
    command = [str(executable), "serve", run["model"], "--config", run["native"]]
    for entry in middleware:
        command.extend(("--middleware", entry))
    os.execve(executable, command, env)


def main():
    os.umask(0o077)
    if len(sys.argv) == 3 and sys.argv[1] == "_run":
        run_engine(sys.argv[2])
        return
    parser = argparse.ArgumentParser(prog="serve_qwen.sh", description=__doc__)
    add_service_config_arguments(parser)
    parser.set_defaults(mode=None)
    sub = parser.add_subparsers(dest="command", required=True)
    modes = ("graph", "eager")
    sub.add_parser("start", help="启动服务，日常默认 CUDA Graph").add_argument(
        "mode", choices=(*modes, "turbo"), nargs="?", help="省略时使用主配置的模式"
    )
    sub.add_parser("restart", help="重启服务并切换模式").add_argument("mode", choices=modes)
    sub.add_parser("stop", help="停服并释放显存")
    sub.add_parser("status", help="查看就绪状态和运行模式")
    sub.add_parser("health", help="检查 API、模型和上下文")
    sub.add_parser("gpu", help="查看 GPU 和显存")
    sub.add_parser("logs", help="查看日志").add_argument("-f", action="store_true", help="实时跟踪")
    args = parser.parse_args()
    service = Service(load_config(args.config, args.overlay, args.mode))
    if args.command in ("start", "restart", "stop"):
        service.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (service.directory.parent / "control.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.command in ("restart", "stop"):
                service.stop()
            if args.command in ("start", "restart"):
                service.start()
    elif args.command == "health":
        model = check_api(service.active_config())
        print(f"就绪 · {model['id']} · {model['max_model_len']} tokens")
    elif args.command == "logs":
        service.logs(args.f)
    else:
        getattr(service, args.command)()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError, httpx.HTTPError) as error:
        sys.exit(f"推理服务 · {error}")
