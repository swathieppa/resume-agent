"""Per-request plumbing: request ID, timing, security headers, request log line,
and a catch-all so a crash becomes a clean 500 instead of a leaked stack trace."""
import re
import time
import uuid

from fastapi import FastAPI, Request

from app.api.errors import error_response, unexpected_error_response
from app.core.logging import get_logger, request_id_var
from app.core.metrics import get_metrics

log = get_logger(__name__)

# A client may supply its own request ID (handy for tracing across services), but only
# in a safe shape: this blocks log-injection tricks such as newlines or odd characters.
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")
_PROBE_PATHS = {"/health", "/ready"}  # polled constantly; don't clutter INFO logs


def _request_id_for(request: Request) -> str:
    supplied = request.headers.get("x-request-id", "")
    return supplied if _SAFE_REQUEST_ID.match(supplied) else str(uuid.uuid4())


class _BodyTooLarge(Exception):
    pass


class BodySizeLimitMiddleware:
    """Reject oversized request bodies BEFORE they are read into memory.

    Two cases, because a client can lie or omit the size:
      * Content-Length says it is too big      -> reject immediately, read nothing.
      * No Content-Length (chunked upload), or a header that understates -> count the bytes as
        they stream in and abort the moment the limit is crossed.

    It is a plain ASGI middleware (not BaseHTTPMiddleware) because it has to wrap the raw
    `receive` stream. The 413 uses the same JSON error shape as every other error.
    """

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.max_bytes:
            await self._reject(scope, receive, send)
            return

        received = 0
        exceeded = False
        rejected = False

        async def counting_receive():
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    exceeded = True
                    raise _BodyTooLarge()
            return message

        async def guarded_send(message):
            # FastAPI catches ANY exception raised while it reads the body and answers 400 itself,
            # so our exception may never reach us. Instead: once the limit was crossed, replace
            # whatever the app tries to send with our own 413, and swallow the rest of its reply.
            nonlocal rejected
            if exceeded:
                if not rejected:
                    rejected = True
                    await self._reject(scope, receive, send)
                return
            await send(message)

        try:
            await self.app(scope, counting_receive, guarded_send)
        except _BodyTooLarge:
            if not rejected:  # the exception did propagate (the app did not swallow it)
                await self._reject(scope, receive, send)

    async def _reject(self, scope, receive, send) -> None:
        response = error_response(
            Request(scope, receive),
            413,
            "request_too_large",
            f"The request body is larger than the {self.max_bytes}-byte limit.",
        )
        await response(scope, receive, send)


def register_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = _request_id_for(request)
        request.state.request_id = request_id
        token = request_id_var.set(request_id)  # every log line now carries this ID
        start = time.perf_counter()
        metrics = get_metrics()
        metrics.request_started()
        try:
            try:
                response = await call_next(request)
            except Exception as exc:  # noqa: BLE001 - last line of defence against bugs
                response = unexpected_error_response(request, exc)

            response.headers["X-Request-ID"] = request_id
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Cache-Control"] = "no-store"  # responses contain personal data
            response.headers["Referrer-Policy"] = "no-referrer"
            limit = getattr(request.state, "rate_limit", None)
            if limit is not None:  # lets clients pace themselves before they hit the wall
                response.headers["X-RateLimit-Limit"] = str(limit.limit)
                response.headers["X-RateLimit-Remaining"] = str(limit.remaining)

            elapsed = time.perf_counter() - start
            # Metrics use the route TEMPLATE ("/v1/resume/generate"), never the raw URL, and
            # collapse every unknown URL into one label, so scanners can't create endless series.
            route = getattr(request.scope.get("route"), "path", None) or "unmatched"
            metrics.http_request(request.method, route, response.status_code, elapsed)

            quiet = request.url.path in _PROBE_PATHS and response.status_code < 400
            (log.debug if quiet else log.info)(
                "request_completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,  # path only: query strings could hold secrets
                    "status": response.status_code,
                    "duration_ms": int(elapsed * 1000),
                    "client_id": getattr(request.state, "client_id", None),  # key fingerprint
                },
            )
            return response
        finally:
            metrics.request_finished()
            request_id_var.reset(token)
