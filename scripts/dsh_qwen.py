"""用项目补丁启动现有 DSH-TUI，保留其工作目录和审批配置。"""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

import httpx
import yaml

from dsh_qwen_config import PRESET, publish, render_connection
from qwen_service import CONFIG, ROOT, Service, api_key, base_url, check_api, load_config, model_name


def render_patch(cfg, runtime):
    patch = yaml.safe_load((ROOT / "configs/dsh-qwen.patch.yml").read_text())
    options = cfg["dsh"] | {"executable": str(Path(cfg["dsh"]["executable"]).expanduser())}
    return render_connection(
        options, runtime, model_name(cfg), base_url(cfg) + "/v1",
        cfg["engine"]["max-model-len"], cfg["engine"]["override-generation-config"]["max_new_tokens"],
        "QWEN_LOCAL_API_KEY", patch=patch,
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG, type=Path)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--patch", type=Path, action="append", default=[], help="额外的 DSH 验收补丁")
    parser.add_argument("--dump-config", action="store_true")
    parser.add_argument("tui_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    preferred = load_config(args.config, args.overlay)
    service = Service(preferred)
    cfg = service.active_config() | {"dsh": preferred["dsh"]}
    if not args.dump_config:
        check_api(cfg)
    patch_text = render_patch(cfg, service.directory)
    digest = hashlib.sha256(patch_text.encode()).hexdigest()[:12]
    patch_path = service.directory / f"dsh-{digest}.yaml"
    publish(patch_path, patch_text)

    executable = str(Path(cfg["dsh"]["executable"]).expanduser())
    command = [executable, "--profile", cfg["dsh"]["profile"], "--patch", str(patch_path)]
    for path in args.patch:
        command.extend(["--patch", str(path.resolve())])
    if args.dump_config:
        command.append("--dump-config")
    env = os.environ.copy()
    env["DSH_TUI_PRESET"] = PRESET
    if not args.dump_config:
        env["QWEN_LOCAL_API_KEY"] = api_key(cfg)
    for name in ("NO_PROXY", "no_proxy"):
        env[name] = ",".join(filter(None, [env.get(name), urlsplit(base_url(cfg)).hostname]))
    os.execve(executable, command + args.tui_args, env)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, httpx.HTTPError, subprocess.CalledProcessError) as error:
        sys.exit(f"DSH 本地 Qwen · {error}")
