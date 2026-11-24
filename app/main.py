"""Application entry point.

Run it with the app FACTORY (no work happens at import time):

    uvicorn app.main:create_app --factory --port 8000
"""
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI

from app.api.dependencies import ConcurrencyGate
from app.api.errors import register_error_handlers
from app.api.middleware import BodySizeLimitMiddleware, register_middleware
from app.api.routes import router
from app.config import PROJECT_ROOT, Settings, get_settings
from app.core.logging import get_logger, setup_logging
from app.core.rate_limit import TokenBucketLimiter
from app.orchestrator.pipeline import ResumePipeline, build_pipeline

VERSION = "1.0.0"
log = get_logger(__name__)


def create_app(
    settings: Optional[Settings] = None,
    pipeline: Optional[ResumePipeline] = None,
    configure_logging: bool = True,
    rate_limiter: Optional[TokenBucketLimiter] = None,
) -> FastAPI:
    """Build the app. Tests pass in their own settings, a fake-LLM pipeline and a fake-clock limiter."""
    settings = settings or get_settings()
    if rate_limiter is None and settings.rate_limit_enabled:
        rate_limiter = TokenBucketLimiter.per_minute(settings.rate_limit_per_minute, settings.rate_limit_burst)
    if configure_logging:
        log_dir = PROJECT_ROOT / settings.log_dir if settings.log_dir else None
        setup_logging(settings.log_level, log_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Build the real LLM pipeline at startup unless one was injected.
        if app.state.pipeline is None:
            app.state.pipeline = build_pipeline(app.state.settings)
        log.info("app_started", extra={"version": VERSION})
        yield
        log.info("app_stopped")

    docs = settings.enable_docs
    app = FastAPI(
        title="Enterprise AI Resume Generator",
        description="Multi-agent resume generation: analysis, ATS optimization, writing and review.",
        version=VERSION,
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.state.settings = settings
    app.state.pipeline = pipeline
    app.state.rate_limiter = rate_limiter if settings.rate_limit_enabled else None
    app.state.gate = ConcurrencyGate()

    # Order matters: Starlette makes the LAST-added middleware the OUTERMOST. The size limit goes in
    # first (inner) so its 413 still passes through the request-context middleware (request ID,
    # security headers, metrics) added after it.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_body_bytes)
    register_middleware(app)
    register_error_handlers(app)
    app.include_router(router)
    return app
