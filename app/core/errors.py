"""Application errors.

Each error carries an HTTP status and a machine-readable code. The API layer
(later) will turn any AppError into a clean JSON error response, so clients
never see stack traces.
"""
from typing import Dict, Optional


class AppError(Exception):
    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, *, failed_stage: Optional[str] = None):
        super().__init__(message)
        self.message = message
        self.failed_stage = failed_stage
        self.headers: Dict[str, str] = {}  # extra HTTP headers for the error response


class PromptInjectionError(AppError):
    status_code = 400
    code = "prompt_injection_detected"


class AuthenticationError(AppError):
    status_code = 401
    code = "unauthorized"


class RateLimitedError(AppError):
    status_code = 429
    code = "rate_limited"

    def __init__(self, message: str, *, retry_after_seconds: int):
        super().__init__(message)
        self.headers = {"Retry-After": str(retry_after_seconds)}


class ServerBusyError(AppError):
    """Too many resume pipelines are already running. Fail fast instead of queueing."""

    status_code = 503
    code = "server_busy"

    def __init__(self, message: str, *, retry_after_seconds: int):
        super().__init__(message)
        self.headers = {"Retry-After": str(retry_after_seconds)}


class PayloadTooLargeError(AppError):
    status_code = 413
    code = "request_too_large"


class ServiceNotReadyError(AppError):
    status_code = 503
    code = "service_not_ready"


class LLMUnavailableError(AppError):
    """The provider(s) could not be reached or kept failing (timeout, rate limit, 5xx)."""

    status_code = 503
    code = "llm_unavailable"


class RequestTimeoutError(AppError):
    """The request's total time budget ran out before a required stage could start."""

    status_code = 504
    code = "request_timeout"


class OutputRejectedError(AppError):
    """The generated content failed the final safety check and is withheld."""

    status_code = 502
    code = "output_rejected"


class ResponseAssemblyError(AppError):
    """Internal: the final response could not be assembled (e.g. restored values broke a limit)."""

    status_code = 500
    code = "response_assembly_failed"


class LLMOutputError(AppError):
    """The LLM replied, but never with valid JSON matching the expected schema."""

    status_code = 502
    code = "llm_invalid_output"
