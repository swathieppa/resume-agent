"""The HTTP endpoints."""
from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse

from app.api.dependencies import (
    acquire_concurrency_slot,
    get_app_settings,
    get_pipeline,
    require_metrics_access,
)
from app.config import Settings
from app.core.errors import PayloadTooLargeError
from app.core.metrics import CONTENT_TYPE as METRICS_CONTENT_TYPE
from app.core.metrics import get_metrics
from app.orchestrator.pipeline import ResumePipeline
from app.schemas.request import ResumeRequest
from app.schemas.response import ErrorResponse, ResumeResponse

router = APIRouter()

_ERRORS = {
    400: {"model": ErrorResponse, "description": "Input rejected (prompt injection detected)"},
    401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
    413: {"model": ErrorResponse, "description": "Request too large"},
    422: {"model": ErrorResponse, "description": "Malformed request"},
    429: {"model": ErrorResponse, "description": "Rate limit exceeded (see the Retry-After header)"},
    502: {"model": ErrorResponse, "description": "The AI returned unusable output"},
    503: {"model": ErrorResponse,
          "description": "AI providers unavailable, or the server is at capacity (see the Retry-After header)"},
    504: {"model": ErrorResponse, "description": "Request exceeded its time budget"},
}


# Plain `def` (not `async def`) on purpose: the pipeline makes slow, BLOCKING LLM calls.
# FastAPI runs plain-`def` routes in a worker thread, so one slow request can't freeze
# every other request the way blocking code inside `async def` would.
# This is the ONLY blocking route; everything cheap (probes, metrics, auth, limits) is `async def`.
@router.post(
    "/v1/resume/generate",
    response_model=ResumeResponse,
    responses=_ERRORS,
    # Check order: authenticate -> rate-limit -> take a concurrency slot (or instant 503) -> run.
    # (acquire_concurrency_slot depends on enforce_rate_limit, which depends on require_api_key.)
    # All of it happens before the body is validated and before a worker thread is used.
    dependencies=[Depends(acquire_concurrency_slot)],
    summary="Generate an ATS-optimized resume from a candidate profile",
)
def generate_resume(
    payload: ResumeRequest,
    request: Request,
    pipeline: ResumePipeline = Depends(get_pipeline),
    settings: Settings = Depends(get_app_settings),
) -> ResumeResponse:
    if len(payload.model_dump_json()) > settings.max_profile_chars:
        raise PayloadTooLargeError(
            f"The request is larger than the {settings.max_profile_chars}-character limit."
        )
    return pipeline.run(payload, request.state.request_id)


@router.get(
    "/metrics",
    include_in_schema=False,  # an operations endpoint, not part of the public API docs
    dependencies=[Depends(require_metrics_access)],  # authenticated but NOT rate-limited
)
async def metrics() -> Response:
    """Prometheus scrape endpoint. `async` so a scrape is never stuck behind busy worker threads."""
    return Response(content=get_metrics().render(), media_type=METRICS_CONTENT_TYPE)


@router.get("/health", summary="Liveness: is the process up?")
async def health() -> dict:
    # `async def`: answered on the event loop, so it stays instant even when every worker thread is busy.
    return {"status": "ok"}


@router.get("/ready", summary="Readiness: can it serve requests?")
async def ready(request: Request):
    # Deliberately does NOT call an LLM: probes run constantly and would burn quota.
    pipeline = request.app.state.pipeline
    if pipeline is None:
        return JSONResponse(status_code=503, content={"status": "not_ready"})
    # An open circuit means DEGRADED (a fallback is serving), not down, so this stays HTTP 200.
    return {"status": "ready", "providers": pipeline.provider_status()}
