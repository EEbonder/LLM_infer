"""共享服务的按需启停、状态和个人密钥管理。"""

import argparse
from contextlib import contextmanager
import fcntl
from ipaddress import ip_address
import json
import os
from pathlib import Path
import re
import shlex
import socket
import sqlite3
import subprocess
import sys
from time import monotonic, sleep, strftime

import httpx
import yaml

from qwen_gateway import Accounts
from qwen_service import ROOT, TMUX, Service, api_key, base_url, check_api, compute_processes, gpu_info, load_config


CONFIG = ROOT / "configs/cluster.yaml"
DEEPSEEK_CLUSTER = ROOT / "configs/cluster-deepseek.yaml"


def running(name):
    return subprocess.run(TMUX + ["has-session", "-t", f"={name}"], capture_output=True).returncode == 0


@contextmanager
def locked(path):
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def port_free(host, port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))


class Cluster:
    def __init__(self, path):
        self.cfg = yaml.safe_load(Path(path).read_text())
        self.name = self.cfg["name"]
        self.root = Path(self.cfg["state-dir"]).expanduser()
        self.runtime = self.root / self.name
        self.snapshot = self.runtime / "cluster.json"
        self.status_file = self.runtime / "gateway-status.json"
        self.gateway_name = self.name + "-gateway"

    def manifest(self):
        return json.loads(self.snapshot.read_text()) if self.snapshot.exists() else None

    def accounts(self):
        self.runtime.mkdir(parents=True, exist_ok=True, mode=0o700)
        return Accounts(self.runtime / "accounts.sqlite3")

    def overview(self):
        state = json.loads(self.status_file.read_text()) if self.status_file.exists() else {}
        state["gateway_running"] = running(self.gateway_name)
        return state

    def resolved(self, profile):
        if profile not in self.cfg["profiles"]:
            raise ValueError("未知拓扑，可选 " + ", ".join(self.cfg["profiles"]))
        gate = self.cfg["gateway"]
        if ip_address(gate["host"]).is_loopback is False or ":" in gate["host"]:
            raise ValueError("共享网关绑定 IPv4 回环地址，外部接入经授权的 HTTPS、VPN 或 SSH 隧道")
        if gate["max-inflight"] < gate["default-user-parallel"] or min(
                gate[name] for name in ("queue-timeout", "request-timeout", "health-interval",
                                        "max-body-mib", "default-user-parallel")) <= 0:
            raise ValueError("网关的容量、超时与正文上限须为有效正数")
        nodes = []
        models = {}
        backends = []
        upstream_key = str(self.runtime / "upstream.key")
        selections = self.cfg["profiles"][profile]
        overlays = self.cfg.get("model-overlays", {})
        first_port = self.cfg["backend-port-start"]
        for model, groups in selections.items():
            overlay = ROOT / overlays[model] if model in overlays else None
            for gpus in groups:
                n = len(nodes)
                worker = load_config(ROOT / self.cfg["models"][model], overlay)
                worker["service"].update({
                    "name": f"{self.name}-node-{n}", "gpus": gpus,
                    "state-dir": str(self.root), "key-file": upstream_key,
                })
                worker["service"].pop("connect-host", None)
                worker["engine"].update({
                    "host": "127.0.0.1", "port": first_port + n,
                    "served-model-name": [model], "tensor-parallel-size": len(gpus),
                    "enable-log-requests": False, "disable-uvicorn-access-log": True,
                })
                worker["engine"].setdefault("middleware", []).append("qwen_worker_auth.WorkerAuth")
                if model == "qwen3.8-27b-fp8":
                    worker["engine"]["reasoning-effort-map"] = {"high": "xhigh"}
                env = worker.setdefault("engine-env", {})
                existing_path = env.get("PYTHONPATH", os.getenv("PYTHONPATH", ""))
                env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "scripts"), existing_path]))
                # 所有 rank 都在同一台服务器。GPU P2P 使用 NVLink，网络引导走回环。
                env.update(VLLM_ENABLE_RESPONSES_API_STORE="0", VLLM_HOST_IP="127.0.0.1",
                           GLOO_SOCKET_IFNAME="lo", NCCL_SOCKET_IFNAME="=lo",
                           NCCL_SOCKET_FAMILY="AF_INET", NCCL_IB_DISABLE="1")
                nodes.append(worker)
                models[model] = worker["engine"]["max-model-len"]
                backends.append({"name": f"node-{n}", "model": model, "url": base_url(worker),
                                 "slots": worker["engine"]["max-num-seqs"]})
        gpus = [i for worker in nodes for i in worker["service"]["gpus"]]
        if not gpus or len(gpus) != len(set(gpus)) or any(not n["service"]["gpus"] for n in nodes):
            raise ValueError("每个实例须分配独立 GPU")
        if gate["port"] in {n["engine"]["port"] for n in nodes}:
            raise ValueError("网关端口与后端端口重复")
        return {"profile": profile, "runtime": str(self.runtime), "gateway": gate, "nodes": nodes,
                "models": models, "backends": backends, "upstream_key": upstream_key,
                "log": str(self.runtime / f"gateway-{strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.log")}

    def preflight(self, data):
        device = gpu_info()
        requested = [i for worker in data["nodes"] for i in worker["service"]["gpus"]]
        if any(i not in device for i in requested):
            raise ValueError("拓扑使用了服务器上不存在的 GPU")
        occupied = {uuid for uuid, _, _ in compute_processes()}
        busy = [i for i in requested if device[i][0] in occupied]
        if busy:
            raise ValueError(f"GPU {busy} 正有工作负载，选择空闲卡的拓扑后重试")
        for cfg in [data["gateway"], *(node["engine"] for node in data["nodes"])]:
            port_free(cfg["host"], cfg["port"])

    def start(self, profile):
        self.runtime.mkdir(parents=True, exist_ok=True, mode=0o700)
        with locked(self.runtime / "cluster.lock"):
            old = self.manifest()
            if running(self.gateway_name) or (old and any(Service(c).running() for c in old["nodes"])):
                raise ValueError("共享服务已启动，请先用 status 检查")
            data = self.resolved(profile or self.cfg["default-profile"])
            own = []
            gateway_started = False
            try:
                with locked(self.root / "control.lock"):
                    self.preflight(data)
                    if any(Service(c).running() for c in data["nodes"]):
                        raise ValueError("同名的实例会话已存在")
                    self.status_file.unlink(missing_ok=True)
                    self.snapshot.write_text(json.dumps(data, ensure_ascii=False, indent=2))
                    api_key(data["nodes"][0], create=True)
                    for cfg in data["nodes"]:
                        service = Service(cfg)
                        service.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
                        service.start()
                        own.append(service)
                    command = shlex.join([sys.executable, "-B", __file__, "_gateway", str(self.snapshot)])
                    subprocess.run(TMUX + ["new-session", "-d", "-s", self.gateway_name, "exec " + command],
                                   check=True)
                    gateway_started = True
                self.wait_ready(data, own)
            except (Exception, KeyboardInterrupt):
                if gateway_started:
                    try:
                        self.stop_gateway()
                    except (OSError, subprocess.SubprocessError) as error:
                        print(f"网关清理 · {error}", file=sys.stderr)
                for service in reversed(own):
                    try:
                        service.stop()
                    except (OSError, ValueError, subprocess.SubprocessError) as error:
                        print(f"实例清理 · {error}", file=sys.stderr)
                raise

    def wait_ready(self, data, services):
        deadline = monotonic() + self.cfg["startup-timeout"]
        while monotonic() < deadline:
            if not running(self.gateway_name):
                raise ValueError(f"网关启动失败，请看 {data['log']}")
            for service in services:
                if not service.running():
                    raise ValueError(f"实例启动失败，请看 {service.last_run()['log']}")
            if len(self.overview().get("backends", [])) == len(services) and all(
                    n["healthy"] for n in self.overview()["backends"]):
                for service in services:
                    check_api(service.active_config())
                g = data["gateway"]
                print(f"共享 API 就绪 · {data['profile']} · http://{g['host']}:{g['port']}/v1")
                return
            sleep(2)
        raise TimeoutError("共享服务启动超时")

    def stop_gateway(self):
        if not running(self.gateway_name):
            return
        target = f"={self.gateway_name}"
        pane = subprocess.check_output(TMUX + ["list-panes", "-t", target, "-F", "#{pane_id}"],
                                       text=True).strip()
        subprocess.run(TMUX + ["send-keys", "-t", pane, "C-c"], check=True)
        deadline = monotonic() + 12
        while monotonic() < deadline and running(self.gateway_name):
            sleep(0.25)
        if running(self.gateway_name):
            raise TimeoutError("网关尚未退出，请检查 logs")

    def stop(self):
        if not self.snapshot.exists():
            print("共享服务尚未启动")
            return
        with locked(self.runtime / "cluster.lock"):
            failures = []
            try:
                self.stop_gateway()
            except (OSError, subprocess.SubprocessError) as error:
                failures.append(str(error))
            for cfg in reversed(self.manifest()["nodes"]):
                try:
                    Service(cfg).stop()
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    failures.append(str(error))
            if failures:
                raise ValueError("；".join(failures))
            self.status_file.unlink(missing_ok=True)
            print("共享服务已停止")

    def status(self, as_json):
        data = self.manifest()
        state = self.overview()
        if as_json:
            print(json.dumps({"profile": data["profile"] if data else None, **state}, ensure_ascii=False))
            return
        if not data:
            print("共享服务尚未启动")
            return
        g = data["gateway"]
        gateway = "运行中" if state["gateway_running"] else "已停止"
        print(f"网关 {gateway} · {data['profile']} · http://{g['host']}:{g['port']}/v1")
        print(f"推理 {state.get('running', 0)} · 排队 {state.get('queued', 0)}")
        health = {n["name"]: n["healthy"] for n in state.get("backends", [])}
        for i, cfg in enumerate(data["nodes"]):
            service = Service(cfg)
            mode = ("就绪" if health.get(f"node-{i}") else "启动中或不可用") if service.running() else "已停止"
            print(f"node-{i} · {mode} · GPU {cfg['service']['gpus']} · TP {cfg['engine']['tensor-parallel-size']}")

    def logs(self, component, follow):
        data = self.manifest()
        if not data:
            raise ValueError("共享服务尚未启动")
        if component == "gateway":
            log = data["log"]
        else:
            index = int(component.removeprefix("node-"))
            if not 0 <= index < len(data["nodes"]):
                raise ValueError("用 status 查看实例编号")
            log = Service(data["nodes"][index]).last_run()["log"]
        os.execvp("tail", ["tail", "-n", "80"] + (["-F"] if follow else []) + [log])

    def keys(self, args):
        db = self.accounts()
        try:
            if args.operation == "list":
                for name, parallel, enabled in db.list():
                    print(f"{name}\t{parallel}\t{'启用' if enabled else '禁用'}")
            elif args.operation == "add":
                parallel = args.parallel if args.parallel is not None else self.cfg["gateway"]["default-user-parallel"]
                if not 1 <= parallel <= self.cfg["gateway"]["max-inflight"]:
                    raise ValueError("用户在途上限应在 1 到服务总上限之间")
                print(db.add(args.user, parallel))
            elif args.operation == "rotate":
                print(db.rotate(args.user))
            else:
                db.enable(args.user, args.operation == "enable")
                print(f"{args.user} · {'已启用' if args.operation == 'enable' else '已禁用'}")
        finally:
            db.db.close()

    def usage(self, user):
        db = self.accounts()
        try:
            print("用户\t状态\t请求\t输入\t输出\t命中前缀\t无用量")
            for row in db.stats(user):
                print("\t".join(map(str, row)))
        finally:
            db.db.close()


def user_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,47}", value):
        raise argparse.ArgumentTypeError("用户名可用字母、数字、点、下划线和连字符，最多 48 字符")
    return value


def run_gateway(path):
    data = json.loads(Path(path).read_text())
    with open(data["log"], "a") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    script = str(ROOT / "scripts/qwen_gateway.py")
    os.execv(sys.executable, [sys.executable, "-B", script, path])


def main():
    os.umask(0o077)
    if len(sys.argv) == 3 and sys.argv[1] == "_gateway":
        run_gateway(sys.argv[2])
        return
    parser = argparse.ArgumentParser(prog="serve_cluster.sh", description=__doc__)
    configs = parser.add_mutually_exclusive_group()
    configs.add_argument("--config", type=Path, default=CONFIG)
    configs.add_argument("--deepseek", action="store_const", const=DEEPSEEK_CLUSTER, dest="config",
                         help="选择独立的 DeepSeek 共享网关")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("start", help="启动共享服务").add_argument("profile", nargs="?")
    sub.add_parser("status", help="查看网关及实例状态").add_argument("--json", action="store_true")
    sub.add_parser("stop", help="停止本共享服务")
    sub.add_parser("gpu", help="查看 GPU 占用")
    logs = sub.add_parser("logs", help="查看网关或 node-N 的日志")
    logs.add_argument("component", nargs="?", default="gateway")
    logs.add_argument("-f", action="store_true", help="持续跟踪")
    keys = sub.add_parser("keys", help="管理个人密钥").add_subparsers(dest="operation", required=True)
    keys.add_parser("list")
    for op in ("add", "disable", "enable", "rotate"):
        command = keys.add_parser(op)
        command.add_argument("user", type=user_name)
        if op == "add":
            command.add_argument("--parallel", type=int)
    sub.add_parser("usage", help="查看每用户汇总用量").add_argument("user", nargs="?", type=user_name)
    args = parser.parse_args()
    cluster = Cluster(args.config)
    if args.command == "start":
        cluster.start(args.profile)
    elif args.command == "status":
        cluster.status(args.json)
    elif args.command == "logs":
        cluster.logs(args.component, args.f)
    elif args.command == "keys":
        cluster.keys(args)
    elif args.command == "usage":
        cluster.usage(args.user)
    elif args.command == "gpu":
        subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                        "--format=csv"], check=True)
    else:
        cluster.stop()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, sqlite3.Error, subprocess.SubprocessError, httpx.HTTPError) as error:
        sys.exit(f"共享服务 · {error}")
    except KeyboardInterrupt:
        sys.exit(130)
