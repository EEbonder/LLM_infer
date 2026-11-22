"""在客户端工作目录打开 DSH，连接共享 Qwen API。"""

import argparse
from getpass import getpass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler, Request

import yaml

from dsh_qwen_config import REMOTE_KEY_ENV, REMOTE_PRESET, publish, render_remote_connection

SCRIPTS = Path(__file__).resolve().parent


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, newurl):
        return None


def check_gateway(url, key, model, context):
    request = Request(url + "/models", headers={"Authorization": "Bearer " + key})
    handlers = [NoRedirect()]
    if urlsplit(url).scheme == "http":
        handlers.append(ProxyHandler({}))
    with build_opener(*handlers).open(request, timeout=8) as response:
        models = json.load(response)["data"]
    card = next((entry for entry in models
                 if entry["id"] == model and entry.get("max_model_len") == context), None)
    if card is None:
        raise ValueError(f"网关未提供 {model}（{context} tokens）")
    output_cap = card.get("max_output_tokens")
    if output_cap is not None and (type(output_cap) is not int or output_cap < 1):
        raise ValueError("网关提供的输出上限无效")
    return output_cap


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.getenv("QWEN_REMOTE_BASE_URL"),
                        help="HTTPS 入口，或 SSH 转发后的回环地址，以 /v1 结尾")
    parser.add_argument("--dsh", default=shutil.which("dsh"), help="本机 dsh 入口")
    parser.add_argument("--profile", default="dsh-tui")
    parser.add_argument("--config", type=Path, help="vllm.yaml 配置文件")
    parser.add_argument("--patch", type=Path, action="append", default=[], help="追加本机 DSH 补丁")
    parser.add_argument("--dump-config", action="store_true")
    parser.add_argument("tui_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.base_url or not args.dsh:
        parser.error("需要 --base-url 和本机 dsh")
    url = args.base_url.rstrip("/")
    parsed = urlsplit(url)
    secure = parsed.scheme == "https" or (parsed.scheme == "http" and
                                          parsed.hostname in {"localhost", "127.0.0.1", "::1"})
    if (not secure or not parsed.hostname or parsed.username is not None or
            parsed.query or parsed.fragment or not parsed.path.endswith("/v1")):
        parser.error("用 HTTPS 或 SSH 隧道的回环地址，以 /v1 结尾")

    executable = shutil.which(args.dsh) or args.dsh
    config_path = args.config or SCRIPTS / "vllm.yaml"
    if args.config is None and not config_path.is_file():
        config_path = SCRIPTS.parent / "configs/vllm.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    engine = cfg["engine"]
    env = os.environ.copy()
    server_output = None
    if not args.dump_config:
        key = env.get(REMOTE_KEY_ENV) or getpass("个人 Qwen API Key：").strip()
        server_output = check_gateway(url, key, engine["served-model-name"][0], engine["max-model-len"])
        if server_output is None:
            # 旧网关未发布输出上限，维持兼容的日常预算。
            server_output = cfg["dsh"]["main-output"]
        env[REMOTE_KEY_ENV] = key
    runtime = Path.home() / ".local/state/llm-infer/dsh-remote"
    patch = render_remote_connection(cfg, runtime, url, executable, profile=args.profile, server_output=server_output)
    path = runtime / ("remote-" + hashlib.sha256(patch.encode()).hexdigest()[:12] + ".yaml")
    publish(path, patch)
    env["DSH_TUI_PRESET"] = REMOTE_PRESET
    for name in ("NO_PROXY", "no_proxy"):
        env[name] = ",".join(filter(None, [env.get(name), parsed.hostname]))
    command = [executable, "--profile", args.profile, "--patch", str(path)]
    for extra in args.patch:
        command.extend(["--patch", str(extra.resolve())])
    if args.dump_config:
        command.append("--dump-config")
    return subprocess.run(command + args.tui_args, env=env).returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except HTTPError as exc:
        sys.exit(f"远程 Qwen · HTTP {exc.code}，请检查个人密钥和网络入口")
    except (ValueError, KeyError, URLError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f"远程 Qwen · {exc}")
