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

from dsh_qwen_config import publish, render_connection


MODEL = "qwen3.8-27b-fp8"
CONTEXT = 262144
PRESET = "qwen-remote-work"
KEY_ENV = "QWEN_REMOTE_API_KEY"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, newurl):
        return None


def check_gateway(url, key):
    request = Request(url + "/models", headers={"Authorization": "Bearer " + key})
    handlers = [NoRedirect()]
    if urlsplit(url).scheme == "http":
        handlers.append(ProxyHandler({}))
    with build_opener(*handlers).open(request, timeout=8) as response:
        models = json.load(response)["data"]
    if not any(m["id"] == MODEL and m["max_model_len"] == CONTEXT for m in models):
        raise ValueError("网关未提供指定的 256K Qwen 模型")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.getenv("QWEN_REMOTE_BASE_URL"),
                        help="HTTPS 入口，或 SSH 转发后的回环地址，以 /v1 结尾")
    parser.add_argument("--dsh", default=shutil.which("dsh"), help="本机 dsh 入口")
    parser.add_argument("--profile", default="dsh-tui")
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
    options = {"executable": executable, "profile": args.profile, "provider": "qwen-remote",
               "display-name": "Qwen 远程 256K",
               "max-active-subagents": 2, "max-depth": 1, "worker-context": 65536,
               "worker-output": 4096, "compaction": 0.90, "worker-compaction": 0.85}
    env = os.environ.copy()
    if not args.dump_config:
        key = env.get(KEY_ENV) or getpass("个人 Qwen API Key：").strip()
        check_gateway(url, key)
        env[KEY_ENV] = key
    runtime = Path.home() / ".local/state/llm-infer/dsh-remote"
    patch = render_connection(options, runtime, MODEL, url, CONTEXT, 8192, KEY_ENV, preset=PRESET)
    path = runtime / ("remote-" + hashlib.sha256(patch.encode()).hexdigest()[:12] + ".yaml")
    publish(path, patch)
    env["DSH_TUI_PRESET"] = PRESET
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
