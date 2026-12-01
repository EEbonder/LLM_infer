"""验证本地 API 的鉴权、文本、推理字段和工具协议。"""

import argparse
import asyncio
from getpass import getpass
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

import httpx

from qwen_service import CONFIG, Service, api_client, api_key, base_url, check_api, load_config, model_name


TOOL = {
    "type": "function",
    "function": {
        "name": "fixture_check",
        "description": "Look up a fixture file and return its test status.",
        "parameters": {
            "type": "object", "properties": {"file": {"type": "string"}},
            "required": ["file"],
        },
    },
}


def events(client, body):
    with client.stream("POST", "/v1/chat/completions", json={**body, "stream": True}) as response:
        response.raise_for_status()
        done = False
        for line in response.iter_lines():
            if line == "data: [DONE]":
                done = True
            elif line.startswith("data: "):
                packet = json.loads(line[6:])
                assert "error" not in packet, packet.get("error")
                yield from packet.get("choices", [])
        assert done, "流未正常结束"


async def check_scheduler(cfg):
    from bench_qwen_api import common_gauges, parse_metrics

    engine = cfg["engine"]
    active = engine["max-num-seqs"]
    capacity = engine["max-num-queued-reqs"]
    queued = capacity - active
    assert active >= 1 and queued >= 1, "验收需要至少一个运行席位和一个等待席位"
    body = {
        "model": model_name(cfg), "stream": True, "temperature": 0, "ignore_eos": True,
        "max_tokens": 4096,
        "messages": [{"role": "user", "content": "Repeat a numbered list in plain text."}],
    }
    tasks = []
    output_events = [0] * capacity

    async with httpx.AsyncClient(
        base_url=base_url(cfg), headers={"Authorization": f"Bearer {api_key(cfg)}"},
        timeout=120, trust_env=False,
    ) as client:
        async def hold(index):
            async with client.stream("POST", "/v1/chat/completions", json=body) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        output_events[index] += 1

        async def wait_counts(running, waiting):
            counts = None
            try:
                async with asyncio.timeout(35):
                    while True:
                        if cfg["service"].get("backend") == "sglang":
                            result = await client.get("/v1/loads", params={"include": "core"})
                            result.raise_for_status()
                            loads = result.json()["loads"]
                            counts = [sum(row[f"num_{key}_reqs"] for row in loads)
                                      for key in ("running", "waiting")]
                        else:
                            result = await client.get("/metrics")
                            result.raise_for_status()
                            values, _ = parse_metrics(result.text, include_histograms=False)
                            peaks = common_gauges(values)
                            counts = [peaks.get(f"num_requests_{key}") for key in ("running", "waiting")]
                        if counts == [running, waiting]:
                            return
                        await asyncio.sleep(0.2)
            except TimeoutError:
                raise AssertionError(f"期望运行/排队 {running}/{waiting}，最后观察到 {counts}") from None

        async def cancel(task):
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        try:
            tasks.extend(asyncio.create_task(hold(i)) for i in range(active))
            await wait_counts(active, 0)
            tasks.extend(asyncio.create_task(hold(i)) for i in range(active, capacity))
            await wait_counts(active, queued)
            extra = await client.post("/v1/chat/completions", json={**body, "stream": False,
                                                                   "max_tokens": 1})
            assert extra.status_code == 503, f"队列已满预期 503，实际 {extra.status_code}"

            await cancel(tasks[-1])  # 此任务是在所有运行席位满时提交的。
            queued -= 1
            await wait_counts(active, queued)
            if queued == 0:
                tasks[-1] = asyncio.create_task(hold(capacity - 1))
                queued = 1
                await wait_counts(active, queued)
            checkpoint = output_events[1]
            await cancel(tasks[0])
            await wait_counts(active, queued - 1)
            async with asyncio.timeout(10):
                while output_events[1] <= checkpoint:
                    await asyncio.sleep(0.1)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        await wait_counts(0, 0)
    print(f"队列、503 和取消通过 · {active} 运行 + {capacity - active} 排队 · 清空后 0/0", flush=True)


def check_protocol(client, model):
    def chat(messages, **extra):
        return {"model": model["id"], "messages": messages, "temperature": 0,
                "max_tokens": 256, "chat_template_kwargs": {"enable_thinking": False}, **extra}

    def complete(body):
        response = client.post("/v1/chat/completions", json=body)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]

    request = chat([{"role": "user", "content": "请用一句中文简单介绍你自己。"}])
    message = complete(request)
    assert message["content"].strip()
    assert not (message.get("reasoning") or message.get("reasoning_content"))
    deltas = [choice["delta"] for choice in events(client, request)]
    assert "".join(delta.get("content") or "" for delta in deltas).strip()
    assert not any(delta.get("reasoning") or delta.get("reasoning_content") for delta in deltas)
    print("非流式、SSE 文本及关闭思考通过", flush=True)

    messages = [{"role": "user", "content":
                 "Call fixture_check with file='smoke.py' now. Report the exact status returned."}]
    request = chat(messages, tools=[TOOL], tool_choice="auto")
    message = complete(request)
    call = message["tool_calls"][0]
    assert call["function"]["name"] == "fixture_check"
    assert json.loads(call["function"]["arguments"]) == {"file": "smoke.py"}
    names = []
    arguments = []
    for choice in events(client, request):
        for part in choice["delta"].get("tool_calls", []):
            names.append(part.get("function", {}).get("name") or "")
            arguments.append(part.get("function", {}).get("arguments") or "")
    assert "".join(names) == "fixture_check"
    assert json.loads("".join(arguments)) == {"file": "smoke.py"}
    replay = messages + [
        {"role": "assistant", "tool_calls": message["tool_calls"]},
        {"role": "tool", "tool_call_id": call["id"], "content": "status is SMOKE_RESULT_7142"},
    ]
    answer = complete(chat(replay, tools=[TOOL], tool_choice="none"))
    assert "SMOKE_RESULT_7142" in answer["content"]
    print("流式与非流式工具参数、工具结果回传通过", flush=True)

    thinking = chat([{"role": "user", "content": "What is 12 multiplied by 13? Briefly explain."}],
                    chat_template_kwargs={"enable_thinking": True}, max_tokens=512)
    reasoning = []
    content = []
    for choice in events(client, thinking):
        delta = choice["delta"]
        reasoning.append(delta.get("reasoning") or delta.get("reasoning_content") or "")
        content.append(delta.get("content") or "")
    assert "".join(reasoning).strip(), "没有独立推理内容"
    assert "156" in "".join(content), "缺少最终回答"
    print("思考模式与最终回答分流通过", flush=True)

    oversized = chat([{"role": "user", "content": " unit" * model["max_model_len"]}], max_tokens=1)
    response = client.post("/v1/chat/completions", json=oversized)
    assert response.status_code == 400, f"超窗输入预期 400，实际 {response.status_code}"
    print("超窗请求明确拒绝", flush=True)


def check_responses(client, model):
    def complete(**body):
        response = client.post("/v1/responses", json={"model": model, "store": False, **body})
        response.raise_for_status()
        return response.json()["output"]

    tool = {"type": "function", **TOOL["function"]}
    question = "Call fixture_check with file='smoke.py' now. Report the exact status returned."
    input_messages = [{"role": "user", "content": question}]
    output = complete(input=input_messages, tools=[tool], tool_choice={"type": "function", "name": tool["name"]},
                      max_output_tokens=512)
    call = next(item for item in output if item["type"] == "function_call")
    assert call["name"] == tool["name"] and json.loads(call["arguments"]) == {"file": "smoke.py"}
    replay = input_messages + [call, {"type": "function_call_output", "call_id": call["call_id"],
                                       "output": "status is SMOKE_RESULT_7142"}]
    answer = complete(input=replay, tools=[tool], tool_choice="none", max_output_tokens=512)
    assert any("SMOKE_RESULT_7142" in block.get("text", "") for item in answer
               for block in item.get("content", []))
    with client.stream("POST", "/v1/responses", json={
            "model": model, "input": "Reply with CHECK_OK.", "store": False,
            "stream": True, "max_output_tokens": 512}) as response:
        response.raise_for_status()
        kinds = {json.loads(line[6:]).get("type") for line in response.iter_lines()
                 if line.startswith("data: ") and line != "data: [DONE]"}
        assert {"response.output_text.delta", "response.completed"} <= kinds, kinds
    refused = client.post("/v1/responses", json={"model": model, "input": "Hello",
                                                 "previous_response_id": "resp_previous"})
    assert refused.status_code == 400
    print("Responses 非流式、SSE 和无状态函数结果回传通过", flush=True)


def check_auth(url):
    with httpx.Client(base_url=url, timeout=10, trust_env=False) as anonymous:
        assert anonymous.get("/v1/models").status_code == 401
        assert anonymous.get("/v1/models", headers={"Authorization": "Bearer invalid"}).status_code == 401


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG, type=Path)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--scheduler", action="store_true", help="单独验证 vLLM 队列、过载和中断")
    parser.add_argument("--gateway", help="共享网关 Base URL，以 /v1 结尾")
    parser.add_argument("--responses", action="store_true", help="独立验证共享网关的 Responses API")
    args = parser.parse_args()
    if args.gateway:
        url = args.gateway.rstrip("/")
        parsed = urlsplit(url)
        allowed = parsed.scheme == "https" or (parsed.scheme == "http" and
                                               parsed.hostname in {"localhost", "127.0.0.1", "::1"})
        if (not allowed or not parsed.hostname or parsed.username is not None or
                parsed.query or parsed.fragment or not parsed.path.endswith("/v1") or args.scheduler):
            parser.error("网关使用回环 HTTP 或 HTTPS Base URL，以 /v1 结尾")
        url = url.removesuffix("/v1")
        check_auth(url)
        cfg = load_config(args.config, args.overlay)
        key = os.getenv("QWEN_REMOTE_API_KEY") or getpass("个人 API Key：")
        with httpx.Client(base_url=url, headers={"Authorization": "Bearer " + key},
                          timeout=120, trust_env=False) as client:
            registry = client.get("/v1/models")
            registry.raise_for_status()
            expected = model_name(cfg)
            model = next(m for m in registry.json()["data"] if m["id"] == expected)
            window = cfg["engine"]["max-model-len"]
            assert model["max_model_len"] == window
            for internal in ("/metrics", "/health", "/v1/internal", "/v1/completions"):
                assert client.get(internal).status_code == 404
            print(f"网关鉴权、路由隔离与窗口通过 · {expected} · {window} tokens", flush=True)
            if args.responses:
                check_responses(client, expected)
            else:
                check_protocol(client, model)
        return

    cfg = Service(load_config(args.config, args.overlay)).active_config()
    model = check_api(cfg)
    check_auth(base_url(cfg))
    print(f"健康检查与鉴权通过 · {model['id']} · {model['max_model_len']} tokens", flush=True)
    if args.scheduler:
        asyncio.run(check_scheduler(cfg))
    else:
        with api_client(cfg) as client:
            check_protocol(client, model)


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, httpx.HTTPError, KeyError, StopIteration, TimeoutError, ValueError) as error:
        sys.exit(f"验收失败 · {error}")
