"""为长预填充期间的 Chat Completions SSE 连接发送注释心跳。"""

from sse_starlette import EventSourceResponse


async def keepalive(request, call_next):
    response = await call_next(request)
    if (request.url.path != "/v1/chat/completions"
            or response.headers.get("content-type", "").split(";", 1)[0] != "text/event-stream"):
        return response
    # Node 的 HTTP 连接空闲计时独立于 DSH 的模型超时。
    return EventSourceResponse(
        response.body_iterator, status_code=response.status_code, headers=dict(response.headers),
        ping=15, sep="\n",
    )
