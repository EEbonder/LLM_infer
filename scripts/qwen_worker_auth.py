"""共享 worker 的所有 HTTP 路由使用内部密钥。"""

import os
from secrets import compare_digest

from starlette.datastructures import Headers
from starlette.responses import JSONResponse


class WorkerAuth:
    def __init__(self, app):
        self.app = app
        self.authorization = ("Bearer " + os.environ["VLLM_API_KEY"]).encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            supplied = Headers(scope=scope).get("authorization", "").encode()
            if not compare_digest(supplied, self.authorization):
                await JSONResponse({"error": "Unauthorized"}, status_code=401)(scope, receive, send)
                return
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        await self.app(scope, receive, send)
