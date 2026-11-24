"""Gemini (Google) provider - the primary LLM, using the free tier."""
import time

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.core.errors import LLMUnavailableError
from app.core.logging import get_logger
from app.llm.base import Completion, LLMClient

log = get_logger(__name__)


# Failures that come back FAST and are often gone a moment later.
_RETRYABLE_STATUS = {429, 500, 502, 503}


def is_transient(exc: BaseException) -> bool:
    """Worth retrying? Only if the failure was fast and could plausibly differ next time.

    NEVER retry a timeout: we already spent the whole time budget, and a second attempt costs
    the same again (the router's fallback provider is a better use of that time). Note the SDK
    passes our timeout to Google as a deadline, so a timeout usually arrives as HTTP 504
    DEADLINE_EXCEEDED rather than as an httpx timeout. Both are excluded here.
    Bad key (401/403), unknown model (404) and bad request (400) can't be fixed by retrying either.
    """
    if isinstance(exc, genai_errors.APIError):
        return exc.code in _RETRYABLE_STATUS
    if isinstance(exc, httpx.TimeoutException):  # check first: it is a subclass of TransportError
        return False
    return isinstance(exc, httpx.TransportError)  # connection refused/reset: instant, may be a blip


class GeminiClient(LLMClient):
    name = "gemini"

    def __init__(self, api_key: str, model: str, timeout_seconds: int, temperature: float = 0.3):
        self._model = model
        self._temperature = temperature
        self._timeout_seconds = timeout_seconds
        # The SDK's timeout is in MILLISECONDS.
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=timeout_seconds * 1000)
        )

    # 2 attempts total, short exponential wait. Kept low: each attempt can take up to
    # `timeout_seconds`, and the router has a fallback provider for the long tail.
    @retry(
        retry=retry_if_exception(is_transient),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        reraise=True,
    )
    def _call(self, system: str, prompt: str, timeout_factor: float) -> str:
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",  # ask Gemini for JSON mode
                temperature=self._temperature,
                # Per-request timeout (milliseconds), scaled for long outputs.
                http_options=types.HttpOptions(timeout=int(self._timeout_seconds * timeout_factor * 1000)),
            ),
        )
        return response.text or ""

    def _complete(
        self, system: str, prompt: str, json_schema: dict, timeout_factor: float = 1.0
    ) -> Completion:
        start = time.perf_counter()
        try:
            text = self._call(system, prompt, timeout_factor)
        except Exception as exc:  # noqa: BLE001 - we translate everything into our own error
            log.warning(
                "llm_call_failed",
                extra={
                    "provider": self.name,
                    "model": self._model,
                    "error_type": type(exc).__name__,
                    "duration_ms": int((time.perf_counter() - start) * 1000),
                },
            )
            raise LLMUnavailableError(f"Gemini call failed ({type(exc).__name__}).") from exc
        log.info(
            "llm_call_ok",
            extra={
                "provider": self.name,
                "model": self._model,
                "duration_ms": int((time.perf_counter() - start) * 1000),
            },
        )
        return Completion(text=text, provider=self.name)
