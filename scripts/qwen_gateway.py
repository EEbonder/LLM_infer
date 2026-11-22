"""共享入口只转发模型 API。TLS 由授权的网络入口负责。"""

import asyncio
from collections import Counter, OrderedDict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import sqlite3
import sys
from time import monotonic

import httpx
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
import uvicorn


def digest(value):
    return sha256(value.encode()).hexdigest()


@dataclass(frozen=True)
class Account:
    name: str
    namespace: str
    parallel: int


class Accounts:
    """密钥散列与汇总计数。提示词和生成内容仅在转发过程中驻留。"""

    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=3, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS accounts (
                name TEXT PRIMARY KEY, key_hash TEXT NOT NULL UNIQUE,
                namespace TEXT NOT NULL, parallel INTEGER NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS usage (
                name TEXT NOT NULL, status INTEGER NOT NULL, requests INTEGER NOT NULL,
                input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL,
                cached_tokens INTEGER NOT NULL, missing_usage INTEGER NOT NULL,
                PRIMARY KEY (name, status)
            );
        """)

    def add(self, name, parallel):
        key = "qw_" + secrets.token_urlsafe(36)
        self.db.execute("INSERT INTO accounts (name,key_hash,namespace,parallel) VALUES (?,?,?,?)",
                        (name, digest(key), secrets.token_hex(32), parallel))
        return key

    def rotate(self, name):
        key = "qw_" + secrets.token_urlsafe(36)
        self.update("UPDATE accounts SET key_hash=? WHERE name=?", (digest(key), name))
        return key

    def update(self, sql, parameters):
        if self.db.execute(sql, parameters).rowcount != 1:
            raise ValueError("找不到用户")

    def enable(self, name, enabled):
        self.update("UPDATE accounts SET enabled=? WHERE name=?", (enabled, name))

    def identify(self, key):
        row = self.db.execute("SELECT name,namespace,parallel FROM accounts "
                              "WHERE key_hash=? AND enabled=1", (digest(key),)).fetchone()
        return Account(*row) if row else None

    def list(self):
        return list(self.db.execute("SELECT name,parallel,enabled FROM accounts ORDER BY name"))

    def record(self, name, status, usage):
        tokens = usage or (0, 0, 0)
        self.db.execute("""
            INSERT INTO usage VALUES (?, ?, 1, ?, ?, ?, ?)
            ON CONFLICT(name,status) DO UPDATE SET
                requests=requests+1, input_tokens=input_tokens+excluded.input_tokens,
                output_tokens=output_tokens+excluded.output_tokens,
                cached_tokens=cached_tokens+excluded.cached_tokens,
                missing_usage=missing_usage+excluded.missing_usage
        """, (name, status, *tokens, int(usage is None)))

    def stats(self, name=None):
        query = "SELECT * FROM usage"
        args = ()
        if name is not None:
            query += " WHERE name=?"
            args = (name,)
        return list(self.db.execute(query + " ORDER BY name,status", args))


class Rejected(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code

    def payload(self):
        return {"error": {"message": str(self), "type": self.code, "code": self.code}}

    def response(self):
        headers = {"Retry-After": "2"} if self.status in (429, 503) else {}
        return JSONResponse(self.payload(), self.status, headers=headers)


@dataclass
class Backend:
    name: str
    model: str
    url: str
    slots: int
    healthy: bool = False
    running: int = 0
    assignments: int = 0


@dataclass(eq=False)
class Ticket:
    user: Account
    model: str
    affinity: str
    future: asyncio.Future
    backend: Backend | None = None


class Admission:
    def __init__(self, settings, backends):
        self.settings = settings
        self.backends = backends
        self.users = Counter()
        self.waiting = OrderedDict()
        self.affinities = OrderedDict()
        self.hits = self.spillovers = 0

    def submit(self, user, model, affinity):
        if self.users[user.name] >= user.parallel:
            raise Rejected(429, "user_parallel_limit", "该用户的在途请求已达上限")
        if not any(node.healthy and node.model == model for node in self.backends):
            raise Rejected(503, "model_unavailable", "该模型暂时没有就绪实例")
        if self.users.total() >= self.settings["max-inflight"]:
            raise Rejected(503, "gateway_queue_full", "共享服务的在途请求已达上限")
        ticket = Ticket(user, model, affinity, asyncio.get_running_loop().create_future())
        self.users[user.name] += 1
        self.waiting.setdefault(user.name, deque()).append(ticket)
        self.dispatch()
        return ticket

    def choose(self, ticket):
        eligible = [node for node in self.backends
                    if node.model == ticket.model and node.healthy and node.running < node.slots]
        if not eligible:
            return None
        least = min(eligible, key=lambda n: (n.running / n.slots, n.assignments))
        if not self.settings["affinity-seconds"]:
            return least
        previous, expires = self.affinities.get(ticket.affinity, (None, 0))
        now = monotonic()
        if previous is not None and expires > now and previous.healthy:
            if previous in eligible and previous.running <= least.running + self.settings["affinity-slack"]:
                self.hits += 1
                node = previous
            else:
                self.spillovers += 1
                node = least
        else:
            previous = node = least
        self.affinities[ticket.affinity] = previous, now + self.settings["affinity-seconds"]
        self.affinities.move_to_end(ticket.affinity)
        if len(self.affinities) > 4096:
            self.affinities.popitem(last=False)
        return node

    def dispatch(self):
        # 每轮从一个用户取一条，仍有等待任务的用户移到队尾。
        while self.waiting:
            for name, pending in self.waiting.items():
                ticket = pending[0]
                if ticket.future.done():
                    continue
                node = self.choose(ticket)
                if node is not None:
                    break
            else:
                return
            pending.popleft()
            if pending:
                self.waiting.move_to_end(name)
            else:
                del self.waiting[name]
            node.running += 1
            node.assignments += 1
            ticket.backend = node
            ticket.future.set_result(node)

    def release(self, ticket):
        name = ticket.user.name
        if ticket.backend is not None:
            ticket.backend.running -= 1
        else:
            pending = self.waiting[name]
            pending.remove(ticket)
            if not pending:
                del self.waiting[name]
        self.users[name] -= 1
        if not self.users[name]:
            del self.users[name]
        self.dispatch()


def token_usage(event):
    usage = (event.get("response") or event).get("usage")
    if not isinstance(usage, dict):
        return None
    detail = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    return (usage.get("prompt_tokens", usage.get("input_tokens")) or 0,
            usage.get("completion_tokens", usage.get("output_tokens")) or 0,
            detail.get("cached_tokens") or 0)


def affinity_key(account, model, body, session):
    messages = body.get("messages", body.get("input", []))
    if not session and isinstance(messages, list):
        first_user = next((m.get("content") for m in messages if isinstance(m, dict)
                           and m.get("role") == "user"), "")
        session = json.dumps(first_user, ensure_ascii=False, sort_keys=True)
    if not session:
        session = messages if isinstance(messages, str) else ""
    return digest("\0".join((account.namespace, model, session)))


async def read_json(request, limit):
    content = bytearray()
    async for chunk in request.stream():
        if len(content) + len(chunk) > limit:
            raise Rejected(413, "request_too_large", "请求正文超过网关上限")
        content.extend(chunk)
    try:
        data = json.loads(content)
    except (ValueError, UnicodeError):
        raise Rejected(400, "invalid_json", "请求需要 JSON 对象") from None
    if not isinstance(data, dict):
        raise Rejected(400, "invalid_json", "请求需要 JSON 对象")
    return data


def select_headers(response, node, wait):
    return {"content-type": response.headers.get("content-type", "application/json"),
            "x-qwen-backend": node.name, "x-qwen-queue-ms": f"{wait:.1f}",
            "cache-control": "no-store", "x-accel-buffering": "no"}


class Inference:
    """并行等客户端断开和转发结果，包括等队列或首 token 的阶段。"""

    def __init__(self, gateway, kind):
        self.gateway = gateway
        self.kind = kind

    async def __call__(self, scope, receive, send):
        request = Request(scope, receive)
        gate = self.gateway
        user = None
        try:
            key, user = gate.authenticate(request)
            try:
                async with asyncio.timeout(gate.settings.get("body-timeout", 20)):
                    body = await read_json(request, gate.settings["max-body-mib"] * 1024**2)
            except TimeoutError:
                raise Rejected(408, "request_body_timeout", "发送请求正文超时") from None
            session = request.headers.get("x-qwen-session", "")[:256]
            model = body.get("model")
            if not isinstance(model, str) or model not in gate.models:
                raise Rejected(404, "model_not_found", "请使用 /v1/models 中的模型名")
            if {"kv_transfer_params", "chat_template", "mm_processor_kwargs"} & body.keys():
                raise Rejected(400, "internal_parameter", "请求包含后端专用参数")
            if self.kind == "responses":
                if body.get("previous_response_id") or body.get("conversation") or body.get("background"):
                    raise Rejected(400, "stateless_responses", "请随请求发送完整输入，网关不保存 Responses 历史")
                tools = body.get("tools") or []
                if not isinstance(tools, list) or any(not isinstance(t, dict) or t.get("type")
                                                      not in {"function", "custom"} for t in tools):
                    raise Rejected(400, "unsupported_tool", "Responses 支持客户端函数工具")
                body["store"] = False
            opts = body.get("stream_options")
            include_usage = isinstance(opts, dict) and bool(opts.get("include_usage"))
            if self.kind == "chat/completions" and body.get("stream"):
                body["stream_options"] = {**(opts if isinstance(opts, dict) else {}), "include_usage": True}
            salt = body.get("cache_salt") or ""
            if not isinstance(salt, str):
                raise Rejected(400, "invalid_cache_salt", "cache_salt 必须是字符串")
            body["cache_salt"] = digest(user.namespace + "\0" + salt)
            # 上游身份和请求 ID 由网关生成，避免跨用户重用预测缓存或请求标识。
            body.pop("user", None)
            body.pop("request_id", None)
        except Rejected as error:
            if user is not None:
                gate.status_counts[error.status] += 1
                gate.accounts.record(user.name, error.status, None)
            await error.response()(scope, receive, send)
            return
        except ClientDisconnect:
            if user is not None:
                gate.status_counts[499] += 1
                gate.accounts.record(user.name, 499, None)
            return

        async def disconnected():
            while (await receive())["type"] != "http.disconnect":
                pass

        work = asyncio.create_task(
            gate.forward(self.kind, key, user, model, body, session, include_usage, scope, receive, send)
        )
        watcher = asyncio.create_task(disconnected())
        try:
            done, _ = await asyncio.wait((work, watcher), return_when=asyncio.FIRST_COMPLETED)
            if work in done:
                await work
        finally:
            for task in (work, watcher):
                if not task.done():
                    task.cancel()
            await asyncio.gather(work, watcher, return_exceptions=True)


class Gateway:
    def __init__(self, manifest):
        self.settings = manifest["gateway"]
        self.runtime = Path(manifest["runtime"])
        self.accounts = Accounts(self.runtime / "accounts.sqlite3")
        self.models = manifest["models"]
        self.output_caps = {}
        for node in manifest["nodes"]:
            engine = node["engine"]
            cap = engine.get("override-generation-config", {}).get("max_new_tokens")
            if cap is not None:
                model = engine["served-model-name"][0]
                self.output_caps[model] = min(cap, self.output_caps.get(model, cap))
        self.admission = Admission(self.settings, [Backend(**row) for row in manifest["backends"]])
        self.status_counts = Counter()
        self.client = httpx.AsyncClient(
            headers={"Authorization": "Bearer " + Path(manifest["upstream_key"]).read_text().strip(),
                     "Accept-Encoding": "identity"},
            timeout=httpx.Timeout(connect=3, read=None, write=20, pool=3),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=16),
            trust_env=False,
        )

    def authenticate(self, request):
        scheme, _, key = request.headers.get("authorization", "").partition(" ")
        user = self.accounts.identify(key) if scheme.lower() == "bearer" and 20 <= len(key) <= 128 else None
        if not user:
            self.status_counts[401] += 1
            raise Rejected(401, "invalid_api_key", "请提供有效的个人 API Key")
        return key, user

    async def list_models(self, request):
        try:
            self.authenticate(request)
        except Rejected as error:
            return error.response()
        return JSONResponse({"object": "list", "data": [
            {"id": name, "object": "model", "created": 0, "owned_by": "local",
             "max_model_len": length,
             **({"max_output_tokens": self.output_caps[name]} if name in self.output_caps else {})}
            for name, length in self.models.items()
        ]}, headers={"Cache-Control": "no-store"})

    async def write_stream(self, response, send, show_usage, result):
        frame = []
        async for line in response.aiter_lines():
            if line:
                frame.append(line)
                continue
            if not frame:
                continue
            body = "\n".join(part[5:].strip() for part in frame if part.startswith("data:"))
            omit = False
            if body and body != "[DONE]":
                try:
                    event = json.loads(body)
                    used = token_usage(event)
                    if used is not None:
                        result["usage"] = used
                    omit = used is not None and event.get("choices") == [] and not show_usage
                    if event.get("error") or event.get("type") in {"error", "response.failed"}:
                        result["status"] = 502
                except (ValueError, AttributeError):
                    pass
            if not omit:
                await send({"type": "http.response.body",
                            "body": ("\n".join(frame) + "\n\n").encode(), "more_body": True})
            frame.clear()
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def forward(self, kind, key, user, model, body, session, include_usage, scope, receive, send):
        ticket = None
        sent = False
        result = {"status": 500, "usage": None}
        enqueued = monotonic()
        try:
            fingerprint = affinity_key(user, model, body, session)
            ticket = self.admission.submit(user, model, fingerprint)
            try:
                async with asyncio.timeout(self.settings["queue-timeout"]):
                    node = await ticket.future
            except TimeoutError:
                raise Rejected(503, "queue_timeout", "排队超过网关等待上限") from None
            if self.accounts.identify(key) is None:
                raise Rejected(401, "invalid_api_key", "API Key 已禁用或轮换")
            wait = (monotonic() - enqueued) * 1000
            async with asyncio.timeout(self.settings["request-timeout"]):
                async with self.client.stream("POST", f"{node.url}/v1/{kind}", json=body) as upstream:
                    if upstream.status_code >= 500:
                        node.healthy = False
                        raise Rejected(503, "backend_unavailable", "推理实例暂时不可用")
                    headers = select_headers(upstream, node, wait)
                    result["status"] = upstream.status_code
                    if "text/event-stream" in headers["content-type"] and upstream.is_success:
                        await send({"type": "http.response.start", "status": upstream.status_code,
                                    "headers": [(k.encode(), v.encode()) for k, v in headers.items()]})
                        sent = True
                        await self.write_stream(upstream, send, include_usage, result)
                    else:
                        payload = await upstream.aread()
                        if upstream.is_success:
                            try:
                                result["usage"] = token_usage(json.loads(payload))
                            except (ValueError, AttributeError):
                                raise Rejected(502, "invalid_backend_response", "推理实例返回无效数据") from None
                        await Response(payload, upstream.status_code, headers)(scope, receive, send)
        except asyncio.CancelledError:
            result["status"] = 499
            raise
        except (Rejected, TimeoutError, httpx.HTTPError) as exc:
            if isinstance(exc, Rejected):
                error = exc
            elif isinstance(exc, (TimeoutError, httpx.TimeoutException)):
                error = Rejected(504, "inference_timeout", "推理超过网关等待上限")
            else:
                if ticket and ticket.backend:
                    ticket.backend.healthy = False
                error = Rejected(503, "backend_unavailable", "推理实例连接中断")
            result["status"] = error.status
            if sent:
                await send({"type": "http.response.body", "more_body": False,
                            "body": ("data: " + json.dumps(error.payload(), ensure_ascii=False) + "\n\n").encode()})
            else:
                await error.response()(scope, receive, send)
        finally:
            if ticket is not None:
                self.admission.release(ticket)
            self.status_counts[result["status"]] += 1
            self.accounts.record(user.name, result["status"], result["usage"])

    async def health(self):
        async def check(node):
            try:
                async with asyncio.timeout(2.5):
                    return (await self.client.get(node.url + "/health")).is_success
            except (httpx.HTTPError, TimeoutError):
                return False

        while True:
            for node, healthy in zip(self.admission.backends,
                                     await asyncio.gather(*(check(n) for n in self.admission.backends))):
                node.healthy = healthy
            self.admission.dispatch()
            state = {
                "running": sum(n.running for n in self.admission.backends),
                "queued": sum(map(len, self.admission.waiting.values())),
                "by_user": dict(self.admission.users),
                "backends": [vars(n) for n in self.admission.backends],
                "statuses": dict(self.status_counts),
                "affinity_hits": self.admission.hits, "affinity_spillovers": self.admission.spillovers,
            }
            pending = self.runtime / "gateway-status.tmp"
            pending.write_text(json.dumps(state, ensure_ascii=False))
            pending.replace(self.runtime / "gateway-status.json")
            await asyncio.sleep(self.settings["health-interval"])

    @asynccontextmanager
    async def lifespan(self, app):
        task = asyncio.create_task(self.health())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await self.client.aclose()
            self.accounts.db.close()

    def application(self):
        routes = [Route("/v1/models", self.list_models, methods=["GET"]),
                  Route("/v1/chat/completions", Inference(self, "chat/completions"), methods=["POST"])]
        if self.settings["responses"]:
            routes.append(Route("/v1/responses", Inference(self, "responses"), methods=["POST"]))
        app = Starlette(routes=routes, lifespan=self.lifespan)
        app.router.redirect_slashes = False
        return app


if __name__ == "__main__":
    os.umask(0o077)
    gateway = Gateway(json.loads(Path(sys.argv[1]).read_text()))
    uvicorn.run(gateway.application(), host=gateway.settings["host"], port=gateway.settings["port"],
                access_log=False, proxy_headers=False, timeout_graceful_shutdown=5,
                limit_concurrency=128, server_header=False)
