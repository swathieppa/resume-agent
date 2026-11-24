"""Turns every kind of failure into ONE consistent JSON error shape:

    {"request_id": "...", "error": {"code": "...", "message": "..."}, "failed_stage": null}

Privacy rules:
  * 422 responses list field locations and rule messages only - never the submitted
    values (FastAPI's default echoes them back, and they may be personal data).
  * Unexpected errors return a generic message and are logged by TYPE and CODE LOCATION,
    not by traceback, because tracebacks can contain user text.
"""
import logging
import traceback
from http import HTTPStatus
from typing import Dict, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.errors import AppError
from app.core.logging import get_logger
from app.core.metrics import get_metrics
from app.schemas.response import ErrorDetail, ErrorResponse

log = get_logger(__name__)


def error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    failed_stage: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
) -> JSONResponse:
    get_metrics().api_error(code)  # every error response in the app passes through here
    body = ErrorResponse(
        request_id=getattr(request.state, "request_id", "-"),
        error=ErrorDetail(code=code, message=message),
        failed_stage=failed_stage,
    )
    return JSONResponse(status_code=status_code, content=body.model_dump(), headers=headers)


def unexpected_error_response(request: Request, exc: Exception) -> JSONResponse:
    """Last-resort handler for bugs. Never leaks details to the client."""
    frame = traceback.extract_tb(exc.__traceback__)[-1] if exc.__traceback__ else None
    log.error(
        "unhandled_error",
        extra={
            "error_type": type(exc).__name__,
            "location": f"{frame.filename.rsplit('/', 1)[-1]}:{frame.lineno}" if frame else "unknown",
        },
        # Full traceback only when debugging: it can contain user-supplied text.
        exc_info=exc if logging.getLogger().isEnabledFor(logging.DEBUG) else None,
    )
    return error_response(request, 500, "internal_error", "An internal error occurred.")


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        log.warning(
            "request_failed",
            extra={"error_code": exc.code, "status": exc.status_code, "failed_stage": exc.failed_stage},
        )
        headers = dict(exc.headers)  # e.g. Retry-After on a 429
        if exc.status_code == 401:
            headers["WWW-Authenticate"] = "ApiKey"
        return error_response(request, exc.status_code, exc.code, exc.message, exc.failed_stage, headers or None)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # loc + msg only. NEVER include `input`: it is the user's submitted data.
        problems = [
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" for err in exc.errors()[:10]
        ]
        return error_response(request, 422, "invalid_request", "Invalid request: " + "; ".join(problems))

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        names = {404: "not_found", 405: "method_not_allowed"}
        code = names.get(exc.status_code, f"http_{exc.status_code}")
        message = HTTPStatus(exc.status_code).phrase
        return error_response(request, exc.status_code, code, message, headers=dict(exc.headers or {}))
