"""Tries providers in order, skipping any whose circuit is open, and falling back to the
next one when a provider is unavailable."""
import time
from typing import Callable, Dict, List

from app.config import Settings
from app.core.errors import LLMUnavailableError
from app.core.logging import get_logger
from app.core.metrics import get_metrics
from app.llm.base import Completion, LLMClient
from app.llm.circuit_breaker import CircuitBreaker

log = get_logger(__name__)


class LLMRouter(LLMClient):
    name = "router"

    def __init__(
        self,
        clients: List[LLMClient],
        failure_threshold: int = 2,
        recovery_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not clients:
            raise ValueError("LLMRouter needs at least one client")
        self._clients = clients
        # One breaker per provider, aligned by position with `clients`.
        self._breakers = [
            CircuitBreaker(c.name, failure_threshold, recovery_seconds, clock) for c in clients
        ]

    def circuit_states(self) -> Dict[str, str]:
        return {c.name: b.state for c, b in zip(self._clients, self._breakers, strict=True)}

    def _complete(
        self, system: str, prompt: str, json_schema: dict, timeout_factor: float = 1.0
    ) -> Completion:
        last = len(self._clients) - 1
        metrics = get_metrics()
        for index, (client, breaker) in enumerate(zip(self._clients, self._breakers, strict=True)):
            last_resort = False
            if not breaker.allow():
                if index != last:
                    log.info("llm_circuit_skip", extra={"provider": client.name})
                    metrics.llm_circuit_skip(client.name)
                    continue
                # The final provider is the last resort: try it even though its circuit is open.
                log.warning("llm_circuit_last_resort", extra={"provider": client.name})
                last_resort = True

            started = time.perf_counter()
            try:
                completion = client._complete(system, prompt, json_schema, timeout_factor)
            except LLMUnavailableError:
                metrics.llm_call(client.name, "unavailable", time.perf_counter() - started)
                breaker.record_failure()
                if index == last:
                    break
                log.warning(
                    "llm_fallback",
                    extra={"failed_provider": client.name, "next_provider": self._clients[index + 1].name},
                )
                metrics.llm_fallback(client.name, self._clients[index + 1].name)
                continue
            except BaseException:
                breaker.cancel_probe()  # a bug is not a provider failure; don't wedge the breaker
                raise
            metrics.llm_call(client.name, "success", time.perf_counter() - started)
            # A deliberate last-resort success is real evidence of recovery; a late result from a
            # call that began before the circuit tripped is not (see CircuitBreaker.record_success).
            breaker.record_success(deliberate=last_resort)
            return completion
        raise LLMUnavailableError("All LLM providers are currently unavailable.")


def build_llm_client(settings: Settings) -> LLMRouter:
    """Wire up the real providers from settings: Gemini first, Ollama as fallback."""
    # Imported here so tests that only use the fake never need the SDKs to initialise.
    from app.llm.gemini_client import GeminiClient
    from app.llm.ollama_client import OllamaClient

    return LLMRouter(
        [
            GeminiClient(
                api_key=settings.gemini_api_key.get_secret_value(),
                model=settings.gemini_model,
                timeout_seconds=settings.llm_timeout_seconds,
            ),
            OllamaClient(
                host=settings.ollama_host,
                model=settings.ollama_model,
                timeout_seconds=settings.llm_timeout_seconds,
            ),
        ],
        failure_threshold=settings.circuit_failure_threshold,
        recovery_seconds=settings.circuit_recovery_seconds,
    )
