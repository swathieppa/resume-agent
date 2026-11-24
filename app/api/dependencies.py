"""Reusable checks that FastAPI runs BEFORE a route's own code ("dependencies").

IMPORTANT: every dependency here is `async def`, on purpose. FastAPI runs plain `def` dependencies
in a limited worker-thread pool, the same pool that carries the long, blocking resume pipelines. If
the pool is full, a plain-`def` auth check would wait in line just to be told "401", and /health
would wait too. These checks are microseconds of CPU, so they run directly on the event loop and
can always answer immediately, even when every worker thread is busy. (Measured: with 80 concurrent
requests, a plain-def /health took up to 4.4 s.)
"""
import math
import threading
from typing import Optional

from fastapi import Depends, Header, Request, Security
from fastapi.security import APIKeyHeader

from app.config import Settings
from app.core.errors import AuthenticationError, RateLimitedError, ServerBusyError, ServiceNotReadyError
from app.core.logging import get_logger
from app.core.rate_limit import TokenBucketLimiter
from app.core.security import verify_api_key
from app.orchestrator.pipeline import ResumePipeline

log = get_logger(__name__)

BUSY_RETRY_AFTER_SECONDS = 10  # a pipeline typically needs tens of seconds, so "try again soon" is honest


async def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


async def get_pipeline(request: Request) -> ResumePipeline:
    pipeline = request.app.state.pipeline
    if pipeline is None:
        raise ServiceNotReadyError("The service is still starting up.")
    return pipeline


def _authenticate(request: Request, provided_key: Optional[str]) -> str:
    """Check a submitted key against the configured ones. Returns the key's fingerprint."""
    settings: Settings = request.app.state.settings
    fingerprint = verify_api_key(provided_key, settings.api_key_list)
    if fingerprint is None:
        # Never log the submitted key. Missing and wrong keys look identical to the caller.
        log.warning(
            "auth_failed",
            extra={
                "reason": "missing" if not provided_key else "invalid",
                "client_ip": request.client.host if request.client else "-",
            },
        )
        raise AuthenticationError("Invalid or missing API key.")
    request.state.client_id = fingerprint  # picked up by the request log line
    return fingerprint


# Declares the API key as a proper OpenAPI SECURITY SCHEME (the docs get an "Authorize" button and
# client generators know auth is required). auto_error=False: WE return the 401, in our own error shape.
api_key_header = APIKeyHeader(
    name="X-API-Key", auto_error=False, description="Your API key. Send it in the X-API-Key header."
)


async def require_api_key(
    request: Request,
    x_api_key: Optional[str] = Security(api_key_header),
) -> str:
    """Reject the request unless it carries a valid X-API-Key."""
    return _authenticate(request, x_api_key)


async def require_metrics_access(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None),
) -> None:
    """Guard for /metrics. Accepts `X-API-Key: <key>` or `Authorization: Bearer <key>`
    (the form Prometheus' built-in scrape authentication uses)."""
    settings: Settings = request.app.state.settings
    if not settings.metrics_require_auth:
        return
    key = x_api_key
    if not key and authorization and authorization.lower().startswith("bearer "):
        key = authorization[7:].strip()
    _authenticate(request, key)


async def enforce_rate_limit(request: Request, client_id: str = Depends(require_api_key)) -> None:
    """Spend one token from the caller's bucket, or reject with 429.

    Depending on `require_api_key` guarantees the ORDER: authenticate first, so only real
    keys ever get a bucket (unauthenticated junk can't grow the limiter's memory).
    """
    limiter: Optional[TokenBucketLimiter] = request.app.state.rate_limiter
    if limiter is None:  # rate limiting switched off
        return
    decision = limiter.try_acquire(client_id)
    request.state.rate_limit = decision  # the middleware turns this into X-RateLimit-* headers
    if not decision.allowed:
        retry_after = max(1, math.ceil(decision.retry_after_seconds))
        log.warning("rate_limited", extra={"client_id": client_id, "retry_after_seconds": retry_after})
        raise RateLimitedError(
            f"Rate limit exceeded. Retry in {retry_after} second(s).", retry_after_seconds=retry_after
        )


class ConcurrencyGate:
    """Counts running pipelines. A tiny lock keeps the check-and-increment atomic even if several
    event loops (threads) share one app, as the test suite does; in production there is one loop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.in_flight = 0

    def try_enter(self, limit: int) -> bool:
        with self._lock:
            if self.in_flight >= limit:
                return False
            self.in_flight += 1
            return True

    def leave(self) -> None:
        with self._lock:
            self.in_flight -= 1


async def acquire_concurrency_slot(request: Request, _: None = Depends(enforce_rate_limit)):
    """Hold one 'pipeline slot' for the duration of the request, or fail FAST with 503.

    Runs after authentication and rate limiting (strangers never take a slot) and BEFORE the route
    is handed to the worker-thread pool, so the pool can never fill up with waiting requests. The
    slot is released in `finally`, so a failing pipeline cannot leak it.
    """
    gate: ConcurrencyGate = request.app.state.gate
    limit = request.app.state.settings.max_concurrent_requests
    if not gate.try_enter(limit):
        log.warning("server_busy", extra={"in_flight": gate.in_flight, "limit": limit})
        raise ServerBusyError(
            "The server is at capacity. Please retry shortly.", retry_after_seconds=BUSY_RETRY_AFTER_SECONDS
        )
    try:
        yield
    finally:
        gate.leave()
