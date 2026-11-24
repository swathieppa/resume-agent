"""Ollama provider - local model, free and private. Used as the fallback."""
import time

import httpx
import ollama
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.core.errors import LLMUnavailableError
from app.core.logging import get_logger
from app.llm.base import Completion, LLMClient

log = get_logger(__name__)


def is_transient(exc: BaseException) -> bool:
    """Retry only fast failures. A timeout already used the full budget, so never retry it.
    Connection refused/reset: Ollama may be starting up. A model that isn't installed
    (ResponseError 404) is not transient."""
    if isinstance(exc, ollama.ResponseError):
        return exc.status_code in {500, 502, 503}
    if isinstance(exc, httpx.TimeoutException):  # check first: it is a subclass of TransportError
        return False
    return isinstance(exc, (httpx.TransportError, ConnectionError))


class OllamaClient(LLMClient):
    name = "ollama"

    def __init__(self, host: str, model: str, timeout_seconds: int, temperature: float = 0.3):
        self._model = model
        self._temperature = temperature
        self._host = host
        self._timeout_seconds = timeout_seconds
        self._clients: dict = {}  # one lightweight HTTP client per timeout value

    def _client_for(self, timeout_factor: float) -> ollama.Client:
        timeout = self._timeout_seconds * timeout_factor
        if timeout not in self._clients:
            self._clients[timeout] = ollama.Client(host=self._host, timeout=timeout)
        return self._clients[timeout]

    @retry(
        retry=retry_if_exception(is_transient),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        reraise=True,
    )
    def _call(self, system: str, prompt: str, json_schema: dict, timeout_factor: float) -> str:
        response = self._client_for(timeout_factor).chat(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            format=json_schema,  # Ollama constrains output to this JSON schema
            options={"temperature": self._temperature},
        )
        return response.message.content or ""

    def _complete(
        self, system: str, prompt: str, json_schema: dict, timeout_factor: float = 1.0
    ) -> Completion:
        start = time.perf_counter()
        try:
            text = self._call(system, prompt, json_schema, timeout_factor)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "llm_call_failed",
                extra={
                    "provider": self.name,
                    "model": self._model,
                    "error_type": type(exc).__name__,
                    "duration_ms": int((time.perf_counter() - start) * 1000),
                },
            )
            raise LLMUnavailableError(f"Ollama call failed ({type(exc).__name__}).") from exc
        log.info(
            "llm_call_ok",
            extra={
                "provider": self.name,
                "model": self._model,
                "duration_ms": int((time.perf_counter() - start) * 1000),
            },
        )
        return Completion(text=text, provider=self.name)
