"""本地和远程模型共用的 DSH provider、子任务和会话摘要设置。"""

import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import yaml


PRESET = "qwen-work"
REMOTE_PRESET = "qwen-remote-work"
REMOTE_KEY_ENV = "QWEN_REMOTE_API_KEY"
EFFORTS = {"off": None, "low": "low", "medium": "medium", "high": "xhigh"}


class JsExpression(str):
    """保留安装版 preset 的 Cordis 表达式。"""


class PresetLoader(yaml.SafeLoader):
    pass


class PresetDumper(yaml.SafeDumper):
    pass


PresetLoader.add_constructor("tag:yaml.org,2002:js",
                             lambda loader, node: JsExpression(loader.construct_scalar(node)))
PresetDumper.add_representer(JsExpression, lambda dumper, value:
                            dumper.represent_scalar("tag:yaml.org,2002:js", value, style="|"))


def rows_at_all_levels(rows):
    for row in rows:
        yield row
        if isinstance(row.get("config"), list):
            yield from rows_at_all_levels(row["config"])


def publish(path, content):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp.write(content)
    os.replace(temp.name, path)


def standard_preset(executable, profile):
    find_package = """
const { createRequire } = require('node:module');
for (const anchor of process.argv.slice(1)) {
    try {
        console.log(createRequire(anchor).resolve('@deepseek-ai/dsh-agent-presets/package.json'));
        process.exit(0);
    } catch (error) {
        if (error.code !== 'MODULE_NOT_FOUND') throw error;
    }
}
process.exit(1);
"""
    home = Path(os.getenv("DSH_HOME") or Path.home() / ".dsh").resolve()
    profile_manifest = home / "profiles" / profile / "package.json"
    resolved = subprocess.run(
        ["node", "-e", find_package, str(Path(executable).resolve()), str(profile_manifest)],
        text=True, encoding="utf-8", capture_output=True,
    )
    if resolved.returncode:
        raise ValueError("找不到本机 DSH 的标准 Agent preset，请检查 dsh 和 dsh-tui profile")
    manifest = resolved.stdout.strip()
    return Path(manifest).parent / "presets/standard/agent.cordis.yml"


def make_work_preset(options, runtime, model, main, worker, large_route, limits, preset):
    source = standard_preset(options["executable"], options.get("profile", "dsh-tui"))
    rows = yaml.load(source.read_text(encoding="utf-8"), Loader=PresetLoader)
    entries = {row["id"]: row for row in rows_at_all_levels(rows) if "id" in row}
    large = {
        "id": "tool-subagent-large",
        "name": "@deepseek-ai/dsh-tool-subagent",
        "config": {"provider": "spawn", "toolName": "subagent_large", "backgroundMode": "continuable"},
    }
    entries["delegation"]["config"].append(large)
    for row, route in ((entries["tool-subagent"], worker), (large, large_route),
                       (entries["tool-subagent-fork"], main)):
        row["config"].update({
            "maxDepth": options["max-depth"],
            "modelSelectionSettings": False,
            "agentOptions": {"provider": route, "model": model, "maxTokens": limits[route][1]},
        })
    entries["tool-subagent-fork"]["config"]["backgroundMode"] = "one-shot"
    entries["tool-subagent"]["config"]["persona"] = (
        "完成父级交给你的任务。只汇报结论、证据文件和测试结果。"
        "详细日志可通过工作目录中的文件路径引用。"
    )
    entries["compaction-basic"]["config"] = {"modelPolicies": [
        {"provider": route, "model": model, "thresholdRatio": ratio,
         "summarizationProvider": route, "summarizationModel": model}
        for route, (_, _, ratio) in limits.items()
    ]}
    composition = yaml.dump(rows, Dumper=PresetDumper, sort_keys=False, allow_unicode=True)
    digest = hashlib.sha256(composition.encode()).hexdigest()[:12]
    root = runtime / f"presets-{digest}"
    publish(root / preset / "agent.cordis.yml", composition)
    title = options.get("preset-title", "Qwen 工作" if preset == PRESET else "远程 Qwen 工作")
    publish(root / preset / "preset.yml", yaml.safe_dump(
        {"name": title, "description": f"{title}的多 Agent 工作配置"}, allow_unicode=True, sort_keys=False,
    ))
    return root


def render_connection(options, runtime, model, url, context, server_output, key_env, patch=None, preset=PRESET):
    if patch is None:
        patch = [{"id": id, "config": {}} for id in
                 ("llm-pi-ai", "agent-default-model", "dsh-tui", "dsh-tui-agent-presets")]
        patch.append({"insert": [{"id": "qwen-subagent-guard"}]})
    entries = {item["id"]: item for row in patch for item in row.get("insert", [row])}
    main = options.get("provider", "qwen-local")
    worker = main + "-worker"
    # 完整的旧基线配置只通过引擎声明主路由预算。
    daily = min(options.get("main-output", server_output), server_output)
    large = min(options.get("large-output", daily), server_output)
    limits = {
        main: (context, daily, options["compaction"]),
        worker: (options["worker-context"], min(options["worker-output"], server_output),
                 options["worker-compaction"]),
    }
    display = {
        main: options.get("display-name", "Qwen 本地 256K"),
        worker: options.get("worker-display-name", "Qwen 子任务"),
    }
    large_route = main
    if large > daily:
        large_route = main + "-long"
        limits[large_route] = (context, large, options["compaction"])
        display[large_route] = options.get("long-display-name", "Qwen 本地长输出")
    providers = entries["llm-pi-ai"]["config"].setdefault("providers", {})
    template_kwargs = {
        "enable_thinking": {"$var": "thinking.enabled"},
        "reasoning_effort": {"$var": "thinking.effort", "omitWhenOff": True},
        **options.get("chat-template-kwargs", {"preserve_thinking": True}),
    }
    for route, (window, output, _) in limits.items():
        providers[route] = {
            "displayName": display[route],
            "api": "openai-completions", "baseURL": url, "apiKeyEnv": key_env,
            "streamIdleTimeoutMs": 1000 * options.get("stream-idle-timeout-s", 300),
            "timeoutMs": 1000 * options.get("request-timeout-s", 900), "reasoning": "off",
            "retryPolicy": {"mode": "normal", "maxRetries": 1},
            "compat": {
                "supportsDeveloperRole": False, "supportsStore": False, "maxTokensField": "max_tokens",
                "thinkingFormat": "chat-template",
                "chatTemplateKwargs": template_kwargs.copy(),
            },
            "models": [{"id": model, "contextWindow": window, "maxTokens": output,
                        "reasoningEfforts": options.get("reasoning-efforts", EFFORTS), "input": ["text"]}],
        }
    entries["agent-default-model"]["config"] = {"provider": main, "model": model}
    entries["dsh-tui"]["config"] = {"provider": main, "model": model, "effort": "off", "preset": preset}
    preset_root = make_work_preset(options, runtime, model, main, worker, large_route, limits, preset)
    entries["dsh-tui-agent-presets"]["config"] = {
        "default": preset, "roots": [{"path": str(preset_root), "trust": "system"}],
    }
    guard = entries["qwen-subagent-guard"]
    guard["name"] = Path(__file__).resolve().with_name("dsh_qwen_limits.mjs").as_uri()
    guard["config"] = {
        "maxActiveSubagents": options["max-active-subagents"], "maxDepth": options["max-depth"],
        "routes": [{"provider": route, "model": model} for route in limits],
        "label": display[main],
    }
    return yaml.safe_dump(patch, sort_keys=False, allow_unicode=True)


def render_remote_connection(cfg, runtime, url, executable, *, profile="dsh-tui", server_output=None):
    dsh, engine = cfg["dsh"], cfg["engine"]
    options = dsh | {
        "executable": executable, "profile": profile,
        "provider": dsh.get("remote-provider", "qwen-remote"),
        "display-name": dsh.get("remote-display-name", "Qwen 远程 256K"),
        "long-display-name": dsh.get("remote-long-display-name", "Qwen 远程长输出"),
        "max-active-subagents": dsh.get("remote-max-active-subagents", dsh["max-active-subagents"]),
    }
    cap = engine["override-generation-config"]["max_new_tokens"]
    if server_output is not None:
        cap = min(cap, server_output)
    return render_connection(
        options, runtime, engine["served-model-name"][0], url, engine["max-model-len"], cap,
        REMOTE_KEY_ENV, preset=REMOTE_PRESET,
    )
